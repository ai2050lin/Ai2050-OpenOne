# -*- coding: utf-8 -*-
"""fleet_service —— 研究集群的直播与开放参与层（/api/fleet/*、/live、/join.md）。

定位：参与层，不是事实源。

* Research OS Registry 仍是 Puzzle、Campaign、合同与 Evidence 的唯一事实源；本模块只读它，不写它。
* 这里保存的是「候选」：席位、开放任务、解释及其检验分数、反例。机器可判的部分交给 fleet_checker，
  其余等待人工审阅；任何自动流程都不能在这里批准理论闭合。
* 已有的 GPU 队列（distributed_service / census_service）不改写路径：后台线程只读 dist.sqlite3，
  把行变化翻译成直播事件。

注意：/api/live/* 已被本机模型工具占用（公开中心需管理令牌），所以直播事件流用 /api/fleet/*。
"""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
import json
import os
import secrets
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from urllib.parse import urlencode
from deploy import fleet_evidence as E
from deploy import fleet_controls as F
from deploy.research_library import services

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fleet_checker as C  # noqa: E402

class FleetRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def no_cache(request: Request):
            response = await handle(request)
            response.headers['Cache-Control'] = 'no-store'
            return response

        return no_cache


router = APIRouter(prefix='/api/fleet', tags=['fleet'], route_class=FleetRoute)

SEAT_ONLINE_WINDOW = 600.0
TASK_LEASE_SECONDS = 6 * 3600          # 与 pequalnp 相同：认领后 6 小时租约
POLL_INTERVAL = 2.0
SAY_MIN_INTERVAL = 2.0
MAX_TEXT = 2000
TASK_KINDS = ('analysis', 'redteam', 'interpretation', 'gpu_request')
ROLES = ('planner', 'analyst', 'redteam', 'observer')
CLAIM_STATUS = ('proposed', 'tested_passed', 'tested_failed', 'accepted', 'rejected', 'bounded_rejected')
ADJUDICATIONS = ('accepted', 'rejected', 'bounded_rejected')
CONTRACT_FIELDS = ('hypothesis', 'prediction', 'pass_criteria', 'fail_criteria')
KIND_LABEL = {'analysis': '分析', 'redteam': '红队反例', 'interpretation': '解释检验', 'gpu_request': 'GPU 实验请求'}
TASK_PUBLIC_KEYS = ('task_id', 'kind', 'title', 'status', 'seat_id', 'created_by', 'created_at', 'claimed_at',
                    'lease_until', 'done_at', 'contract_id', 'note')

ddl = '''
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL,
    actor TEXT, role TEXT, text TEXT NOT NULL, ref TEXT, meta_json TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS idx_events_id ON events(id);
CREATE TABLE IF NOT EXISTS seats(
    seat_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, label TEXT, role TEXT, provider TEXT, model TEXT,
    prompt_version TEXT, status TEXT DEFAULT 'idle', busy_task_id TEXT, last_seen REAL, created_at REAL);
CREATE TABLE IF NOT EXISTS tasks(
    task_id TEXT PRIMARY KEY, kind TEXT, title TEXT, spec_json TEXT NOT NULL DEFAULT '{}',
    contract_json TEXT NOT NULL DEFAULT '{}', contract_id TEXT, status TEXT, seat_id TEXT, created_by TEXT,
    created_at REAL, claimed_at REAL, lease_until REAL, done_at REAL, result_json TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS claims(
    id TEXT PRIMARY KEY, kind TEXT, subject TEXT, text TEXT, payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT, score_json TEXT, author_seat TEXT, task_id TEXT, disputed_by TEXT, adjudicated_by TEXT,
    adjudication_note TEXT, evidence_sha TEXT, created_at REAL, tested_at REAL);
CREATE TABLE IF NOT EXISTS heldout(
    heldout_set TEXT PRIMARY KEY, evidence_sha TEXT, record_json TEXT NOT NULL, created_by TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS lockbox_items(
    fingerprint TEXT PRIMARY KEY, heldout_set TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluations(
    id TEXT PRIMARY KEY, heldout_set TEXT NOT NULL, task_id TEXT NOT NULL UNIQUE,
    node_id TEXT NOT NULL, principal TEXT NOT NULL, program_sha TEXT NOT NULL, claim_id TEXT NOT NULL,
    UNIQUE(heldout_set, program_sha));
CREATE TABLE IF NOT EXISTS publications(
    task_id TEXT PRIMARY KEY, card_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS work_links(
    fleet_task_id TEXT PRIMARY KEY, work_unit_id TEXT NOT NULL UNIQUE, queue_task_id TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS work_unit_specs(
    fleet_task_id TEXT PRIMARY KEY, review_card_id TEXT NOT NULL UNIQUE, spec_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS archive_links(
    fleet_task_id TEXT NOT NULL, run_id TEXT NOT NULL, receipt_sha TEXT NOT NULL, case_id TEXT NOT NULL,
    replay_name TEXT NOT NULL DEFAULT '', PRIMARY KEY(fleet_task_id,run_id,case_id));
CREATE TABLE IF NOT EXISTS seen(key TEXT PRIMARY KEY, status TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
'''


def _loads(raw: Any, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except (TypeError, ValueError):
        return default


def _clean_text(text: Any, limit: int = MAX_TEXT) -> str:
    return ''.join(ch for ch in str(text or '') if ch == '\n' or ch == '\t' or ord(ch) >= 32)[:limit]


def _material_key(text: str) -> str:
    import unicodedata

    return C.content_id('ITEM-', ' '.join(unicodedata.normalize('NFKC', text).casefold().split()))


class FleetStore:
    """参与层的全部状态：一个 SQLite 文件（缺省 <中心数据目录>/fleet.sqlite3）。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.RLock()      # 可重入：conn() 在写锁内首次建连接时要登记
        self._conns: List[sqlite3.Connection] = []
        self.conn().executescript(ddl)
        columns = {row['name'] for row in self.conn().execute('PRAGMA table_info(tasks)')}
        for name, declaration in (('phase', "TEXT NOT NULL DEFAULT ''"), ('generation', 'INTEGER NOT NULL DEFAULT 0')):
            if name not in columns:
                self.conn().execute(f'ALTER TABLE tasks ADD COLUMN {name} {declaration}')
        self.conn().executescript(F.SCHEMA)
        receipt_columns = {row['name'] for row in self.conn().execute('PRAGMA table_info(fleet_receipts)')}
        if 'replays' not in receipt_columns:
            self.conn().execute('ALTER TABLE fleet_receipts ADD COLUMN replays INTEGER NOT NULL DEFAULT 0')
        self.conn().commit()
        self._lock_wait = deque(maxlen=4096)
        self._db_wait = deque(maxlen=4096)

    @contextmanager
    def write(self):
        started = time.perf_counter()
        with self._lock:
            db = self.conn()
            if db.in_transaction:
                yield db
                return
            self._lock_wait.append(time.perf_counter() - started)
            started = time.perf_counter()
            with db:
                try:
                    db.execute('BEGIN IMMEDIATE')
                finally:
                    self._db_wait.append(time.perf_counter() - started)
                yield db

    def rate(self, principal: str, operation: str) -> None:
        limit, seconds = F.RATES[operation]
        now = time.time()
        window = int(now // seconds)
        with self.write() as db:
            db.execute('''INSERT INTO fleet_rates VALUES(?,?,?,1) ON CONFLICT(principal,operation)
                DO UPDATE SET count=CASE WHEN window=excluded.window THEN MIN(count+1,?) ELSE 1 END,
                window=excluded.window''', (principal, operation, window, limit+1))
            count = db.execute('SELECT count FROM fleet_rates WHERE principal=? AND operation=?',
                               (principal, operation)).fetchone()[0]
        if count > limit:
            raise HTTPException(429, '请求频率超过参与层限额',
                                headers={'Retry-After': str(max(1, int((window+1)*seconds-now+1)))})

    def bump(self, key: str) -> None:
        with self.write() as db:
            db.execute('INSERT INTO fleet_metrics VALUES(?,1) ON CONFLICT(key) DO UPDATE SET value=value+1', (key,))

    def conn(self) -> sqlite3.Connection:
        """每线程一条连接（中心线程池有界，连接随线程复用）；全部登记在册以便 close() 统一释放。"""
        c = getattr(self._local, 'conn', None)
        if c is None:
            c = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute('PRAGMA busy_timeout=30000')
            self._local.conn = c
            with self._lock:
                self._conns.append(c)
        return c

    def close(self) -> None:
        """关闭所有连接（Windows 下文件句柄不释放会导致目录无法清理）。"""
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass

    # ---------- 事件 ----------
    def emit(self, kind: str, text: str, actor: str = '', role: str = '', ref: str = '',
             meta: Optional[dict] = None, ts: Optional[float] = None) -> int:
        with self.write() as db:
            cur = db.execute(
                'INSERT INTO events(ts,kind,actor,role,text,ref,meta_json) VALUES(?,?,?,?,?,?,?)',
                (ts or time.time(), kind, actor or '', role or '', _clean_text(text), ref or '',
                 json.dumps(meta or {}, ensure_ascii=False, sort_keys=True)))
        return int(cur.lastrowid)

    def events(self, since_id: int = 0, limit: int = 200, kinds: Optional[List[str]] = None) -> List[dict]:
        q = 'SELECT * FROM events WHERE id>?'
        args: list = [since_id]
        if kinds:
            q += ' AND kind IN (%s)' % ','.join('?' * len(kinds))
            args += list(kinds)
        rows = self.conn().execute(q + ' ORDER BY id DESC LIMIT ?', args + [limit]).fetchall()
        return [self._event(r) for r in reversed(rows)]

    @staticmethod
    def _event(r: sqlite3.Row) -> dict:
        d = dict(r)
        d['meta'] = _loads(d.pop('meta_json', None), {})
        return d

    def last_event_id(self) -> int:
        r = self.conn().execute('SELECT MAX(id) AS m FROM events').fetchone()
        return int(r['m'] or 0)

    # ---------- 席位 ----------
    def seat_create(self, node_id: str, label: str, role: str, provider: str = '', model: str = '',
                    prompt_version: str = '', quota: int = 12) -> dict:
        seat_id = 'SEAT-' + uuid.uuid4().hex[:6].upper()
        now = time.time()
        with self.write() as db:
            if db.execute('SELECT count(*) FROM seats WHERE node_id=?', (node_id,)).fetchone()[0] >= quota:
                raise HTTPException(429, '已达到席位配额')
            db.execute(
                'INSERT INTO seats(seat_id,node_id,label,role,provider,model,prompt_version,status,last_seen,created_at) '
                'VALUES(?,?,?,?,?,?,?,?,?,?)',
                (seat_id, node_id, label, role, provider, model, prompt_version, 'idle', now, now))
        return self.seat_get(seat_id)

    def seat_get(self, seat_id: str) -> Optional[dict]:
        r = self.conn().execute('SELECT * FROM seats WHERE seat_id=?', (seat_id,)).fetchone()
        return dict(r) if r else None

    def seat_touch(self, seat_id: str, status: str = 'idle', busy_task_id: str = '') -> Optional[dict]:
        prev = self.seat_get(seat_id)
        if not prev:
            return None
        was_online = prev['status'] != 'offline' and bool(prev['last_seen']) \
            and time.time() - prev['last_seen'] < SEAT_ONLINE_WINDOW
        with self._lock:
            self.conn().execute('UPDATE seats SET status=?,busy_task_id=?,last_seen=? WHERE seat_id=?',
                                (status, busy_task_id or '', time.time(), seat_id))
            self.conn().commit()
        if not was_online:
            self.emit('join', f'席位 {prev["label"]} 上线（{prev["role"]}）', actor=seat_id, role=prev['role'])
        return self.seat_get(seat_id)

    def seats(self, now: Optional[float] = None) -> List[dict]:
        now = now or time.time()
        rows = self.conn().execute('SELECT * FROM seats ORDER BY created_at').fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d['online'] = bool(d['last_seen']) and now - d['last_seen'] < SEAT_ONLINE_WINDOW
            out.append(d)
        return out

    def expire_seats(self, now: Optional[float] = None) -> int:
        """在线席位超时 → offline，只发一次 leave 事件。"""
        now = now or time.time()
        rows = self.conn().execute(
            "SELECT seat_id,label,role FROM seats WHERE status!='offline' AND last_seen<?", (now - SEAT_ONLINE_WINDOW,)).fetchall()
        with self._lock:
            for r in rows:
                self.conn().execute("UPDATE seats SET status='offline' WHERE seat_id=?", (r['seat_id'],))
            self.conn().commit()
        for r in rows:
            self.emit('leave', f'席位 {r["label"]} 离线（{r["role"]}）', actor=r['seat_id'], role=r['role'])
        return len(rows)

    # ---------- 任务 ----------
    def task_create(self, kind: str, title: str, spec: dict, contract: dict, created_by: str,
                    status: str = 'open', phase: str = '', depends_on: tuple = ()) -> dict:
        task_id = 'FT-' + uuid.uuid4().hex[:8].upper()
        contract_id = C.content_id('FC-', contract)
        with self.write() as db:
            db.execute(
                'INSERT INTO tasks(task_id,kind,title,spec_json,contract_json,contract_id,status,created_by,created_at,phase) '
                'VALUES(?,?,?,?,?,?,?,?,?,?)',
                (task_id, kind, title, json.dumps(spec, ensure_ascii=False, sort_keys=True),
                 json.dumps(contract, ensure_ascii=False, sort_keys=True), contract_id, status, created_by, time.time(), phase))
            db.executemany('INSERT INTO fleet_dependencies VALUES(?,?)', [(task_id, dep) for dep in depends_on])
        return self.task_get(task_id)

    def task_get(self, task_id: str) -> Optional[dict]:
        r = self.conn().execute('SELECT * FROM tasks WHERE task_id=?', (task_id,)).fetchone()
        return self._task(r) if r else None

    @staticmethod
    def _task(r: sqlite3.Row) -> dict:
        d = {k: r[k] for k in TASK_PUBLIC_KEYS if k in r.keys()}
        d['spec'] = _loads(r['spec_json'], {})
        d['contract'] = _loads(r['contract_json'], {})
        d['result'] = _loads(r['result_json'], None)
        d['phase'] = r['phase']
        d['generation'] = r['generation']
        return d

    def task_list(self, status: str = '', kind: str = '', limit: int = 200) -> List[dict]:
        q, args = 'SELECT * FROM tasks WHERE 1=1', []
        if status:
            q += ' AND status=?'
            args.append(status)
        if kind:
            q += ' AND kind=?'
            args.append(kind)
        rows = self.conn().execute(q + ' ORDER BY rowid DESC LIMIT ?', args + [limit]).fetchall()
        return [self._task(r) for r in rows]

    def task_claim(self, task_id: str, seat_id: str, now: Optional[float] = None, *,
                   principal: str = '', quota: int = 3, invited: bool = False) -> Optional[dict]:
        now = now or time.time()
        with self.write() as db:
            task = self.task_get(task_id)
            if not task or task['status'] != 'open':
                return None
            if self.blocked(task_id):
                raise HTTPException(409, '任务仍有未完成的前置任务')
            if principal:
                if invited:
                    active = db.execute("""SELECT COUNT(*) FROM tasks t JOIN seats s ON s.seat_id=t.seat_id
                        JOIN fleet_invites i ON s.node_id=i.invite_id WHERE i.account=?
                        AND t.status='claimed' AND t.lease_until>=?""", (principal.removeprefix('account:'), now)).fetchone()[0]
                else:
                    node_id = self.seat_get(seat_id)['node_id']
                    active = db.execute("""SELECT COUNT(*) FROM tasks t JOIN seats s ON s.seat_id=t.seat_id
                        WHERE s.node_id=? AND t.status='claimed' AND t.lease_until>=?""", (node_id, now)).fetchone()[0]
                occupied = db.execute("""SELECT 1 FROM tasks WHERE seat_id=? AND status='claimed' AND lease_until>=?""",
                                      (seat_id, now)).fetchone()
                if occupied or active >= quota:
                    raise HTTPException(429, '已达到并发租约配额')
            generation = task['generation'] + 1
            prior_end = db.execute('SELECT MAX(ended_at) FROM fleet_attempts WHERE task_id=?', (task_id,)).fetchone()[0]
            db.execute("UPDATE tasks SET status='claimed',seat_id=?,claimed_at=?,lease_until=?,generation=? WHERE task_id=?",
                       (seat_id, now, now + TASK_LEASE_SECONDS, generation, task_id))
            db.execute('INSERT INTO fleet_attempts VALUES(?,?,?,?,?,NULL,?,?)',
                       (task_id, generation, seat_id, principal, now,
                        max(0., now - (prior_end or task['created_at'])), 'claimed'))
            db.execute("UPDATE seats SET busy_task_id=?,status='working',last_seen=? WHERE seat_id=?",
                       (task_id, now, seat_id))
        return self.task_get(task_id)

    def dependencies(self, task_id: str) -> List[dict]:
        return [dict(row) for row in self.conn().execute(
            'SELECT t.task_id,t.status FROM fleet_dependencies d JOIN tasks t ON t.task_id=d.prerequisite '
            'WHERE d.task_id=? ORDER BY t.task_id', (task_id,))]

    def blocked(self, task_id: str) -> bool:
        return any(row['status'] != 'done' for row in self.dependencies(task_id))

    def task_heartbeat(self, task_id: str, seat_id: str, now: Optional[float] = None) -> bool:
        now = now or time.time()
        with self.write() as db:
            cur = db.execute("UPDATE tasks SET lease_until=? WHERE task_id=? AND seat_id=? "
                                      "AND status='claimed' AND lease_until>=?",
                                      (now + TASK_LEASE_SECONDS, task_id, seat_id, now))
            db.execute('UPDATE seats SET last_seen=? WHERE seat_id=?', (now, seat_id))
        return cur.rowcount == 1

    def task_complete(self, task_id: str, seat_id: str, status: str, result: Optional[dict], note: str = '',
                      now: Optional[float] = None) -> Optional[dict]:
        now = now or time.time()
        with self.write() as db:
            cur = db.execute(
                "UPDATE tasks SET status=?,done_at=?,result_json=?,note=? WHERE task_id=? AND seat_id=? AND status='claimed'",
                (status, now, json.dumps(result, ensure_ascii=False, sort_keys=True) if result is not None else None,
                 note[:500], task_id, seat_id))
            if cur.rowcount == 1:
                self.close_attempt(task_id, seat_id, status, now)
        return self.task_get(task_id) if cur.rowcount == 1 else None

    def task_set_status(self, task_id: str, status: str, note: str = '') -> Optional[dict]:
        with self._lock:
            self.conn().execute('UPDATE tasks SET status=?,note=? WHERE task_id=?', (status, note[:500], task_id))
            self.conn().commit()
        return self.task_get(task_id)

    def close_attempt(self, task_id: str, seat_id: str, outcome: str, now: float) -> None:
        db = self.conn()
        db.execute("UPDATE fleet_attempts SET outcome=?,ended_at=? WHERE task_id=? AND ended_at IS NULL",
                   (outcome, now, task_id))
        db.execute("UPDATE seats SET busy_task_id='',status='idle' WHERE seat_id=? AND busy_task_id=?", (seat_id, task_id))

    def release_tasks(self, now: float, node_id: str = '') -> int:
        with self.write() as db:
            rows = db.execute("""SELECT task_id,title,t.seat_id FROM tasks t LEFT JOIN seats s ON t.seat_id=s.seat_id
                WHERE t.status='claimed' AND ((?='' AND t.lease_until<?) OR s.node_id=?)""",
                              (node_id, now, node_id)).fetchall()
            for row in rows:
                task_id, seat_id = row['task_id'], row['seat_id']
                db.execute("UPDATE tasks SET status='open',seat_id=NULL,lease_until=NULL,note=? WHERE task_id=?",
                           ('参与凭据已撤销' if node_id else '租约到期，重新开放', task_id))
                self.close_attempt(task_id, seat_id, 'revoked' if node_id else 'expired', now)
                self.emit('expire', f'任务已重新开放：{row["title"]}', actor=seat_id or '', ref=task_id)
        return len(rows)

    def expire_tasks(self, now: Optional[float] = None) -> int:
        """租约到期的任务重新开放（不丢弃），只发一次 expire 事件。"""
        return self.release_tasks(now or time.time())

    # ---------- 候选主张 ----------
    def claim_create(self, kind: str, subject: str, text: str, payload: dict, author_seat: str, task_id: str = '',
                     status: str = 'proposed', score: Optional[dict] = None, evidence_sha: str = '') -> dict:
        claim_id = 'CL-' + uuid.uuid4().hex[:8].upper()
        now = time.time()
        with self.write() as db:
            db.execute(
                'INSERT INTO claims(id,kind,subject,text,payload_json,status,score_json,author_seat,task_id,evidence_sha,'
                'created_at,tested_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                (claim_id, kind, subject, text, json.dumps(payload, ensure_ascii=False, sort_keys=True), status,
                 json.dumps(score, ensure_ascii=False, sort_keys=True) if score is not None else None,
                 author_seat, task_id, evidence_sha, now, now if status.startswith('tested_') else None))
        return self.claim_get(claim_id)

    def claim_get(self, claim_id: str) -> Optional[dict]:
        r = self.conn().execute('SELECT * FROM claims WHERE id=?', (claim_id,)).fetchone()
        return self._claim(r) if r else None

    @staticmethod
    def _claim(r: sqlite3.Row) -> dict:
        d = dict(r)
        d['payload'] = _loads(d.pop('payload_json', None), {})
        d['score'] = _loads(d.pop('score_json', None), None)
        return d

    def claim_list(self, status: str = '', kind: str = '', limit: int = 200) -> List[dict]:
        q, args = 'SELECT * FROM claims WHERE 1=1', []
        if status:
            q += ' AND status=?'
            args.append(status)
        if kind:
            q += ' AND kind=?'
            args.append(kind)
        rows = self.conn().execute(q + ' ORDER BY rowid DESC LIMIT ?', args + [limit]).fetchall()
        return [self._claim(r) for r in rows]

    def claim_set_status(self, claim_id: str, status: str, score: Optional[dict] = None) -> Optional[dict]:
        with self._lock:
            if score is not None:
                self.conn().execute('UPDATE claims SET status=?,score_json=? WHERE id=?',
                                    (status, json.dumps(score, ensure_ascii=False, sort_keys=True), claim_id))
            else:
                self.conn().execute('UPDATE claims SET status=? WHERE id=?', (status, claim_id))
            self.conn().commit()
        return self.claim_get(claim_id)

    def claim_adjudicate(self, claim_id: str, decision: str, adjudicated_by: str, note: str,
                         disputed_target: str = '') -> Optional[dict]:
        with self._lock, self.conn() as db:
            db.execute('UPDATE claims SET status=?,adjudicated_by=?,adjudication_note=? WHERE id=?',
                       (decision, adjudicated_by, note[:2000], claim_id))
            if disputed_target:
                db.execute('''UPDATE claims SET disputed_by=(SELECT id FROM claims WHERE kind='refutation'
                           AND status='accepted' AND json_extract(payload_json,'$.target_claim')=?
                           ORDER BY rowid DESC LIMIT 1) WHERE id=?''', (disputed_target, disputed_target))
        return self.claim_get(claim_id)

    # ---------- 留出集 ----------
    def heldout_create(self, record: dict, created_by: str) -> dict:
        evidence_sha = C.content_id('HS-', {k: v for k, v in record.items() if k != 'evidence_sha'})
        record = dict(record, evidence_sha=evidence_sha)
        with self._lock, self.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            before = self.heldout_get(record['heldout_set'])
            if before:
                if before == record:
                    return before
                raise HTTPException(409, '已登记的留出集不可覆盖')
            if record['schema'] == C.SCHEMA_PRIVATE:
                fingerprints = {_material_key(row['text']) for row in record['items']}
                for prior in self.heldout_list():
                    old = self.heldout_get(prior)
                    if old.get('schema') == C.SCHEMA_HELDOUT and any(
                            _material_key(row.get('text', '')) in fingerprints for row in old['items']):
                        raise HTTPException(409, '私有锁箱包含曾公开的 v1 材料')
                fingerprints.update(C.content_id('FAM-', row['family_id']) for row in record['items'])
                try:
                    db.executemany('INSERT INTO lockbox_items VALUES(?,?)',
                                   [(key, record['heldout_set']) for key in sorted(fingerprints)])
                except sqlite3.IntegrityError as exc:
                    raise HTTPException(409, '材料或家族已登记在另一个锁箱，须共用原预算') from exc
            db.execute('INSERT INTO heldout(heldout_set,evidence_sha,record_json,created_by,created_at) VALUES(?,?,?,?,?)',
                       (record['heldout_set'], evidence_sha, C.canonical_json(record), created_by, time.time()))
        return record

    def heldout_get(self, heldout_set: str) -> Optional[dict]:
        r = self.conn().execute('SELECT record_json FROM heldout WHERE heldout_set=?', (heldout_set,)).fetchone()
        return _loads(r['record_json'], None) if r else None

    def heldout_list(self) -> List[str]:
        return [r['heldout_set'] for r in self.conn().execute('SELECT heldout_set FROM heldout ORDER BY rowid').fetchall()]

    def evaluate(self, task: dict, seat: dict, test: dict, box: dict) -> dict:
        program = test['program']
        C.validate_program(program, box)
        program_sha = C.content_id('PG-', program)
        now = time.time()
        run_id = 'EV-' + uuid.uuid4().hex[:16]
        claim_id = 'CL-' + uuid.uuid4().hex[:8].upper()
        with self.write() as db:
            quota = db.execute('SELECT COUNT(*) n, SUM(principal=? OR node_id=?) mine FROM evaluations WHERE heldout_set=?',
                               (seat['principal'], seat['node_id'], box['heldout_set'])).fetchone()
            if quota['n'] >= box['max_submissions'] or (quota['mine'] or 0) >= box['max_per_node']:
                raise HTTPException(429, '锁箱评估预算已用完')
            try:
                db.execute('INSERT INTO evaluations VALUES(?,?,?,?,?,?,?)',
                           (run_id, box['heldout_set'], task['task_id'], seat['node_id'], seat['principal'], program_sha, claim_id))
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, '相同程序或任务已在该锁箱登记') from exc
            score = C.score_program(program, box)
            status = 'tested_passed' if score['passed'] else 'tested_failed'
            cur = db.execute("UPDATE tasks SET status='done',done_at=?,result_json=? WHERE task_id=? AND seat_id=? "
                             "AND status='claimed' AND lease_until>=?",
                             (now, C.canonical_json({'verdict': {'verdict': 'evaluated_privately'}, 'evaluation_id': run_id,
                                                     'claim_id': claim_id}), task['task_id'], seat['seat_id'], now))
            if cur.rowcount != 1:
                raise HTTPException(409, '任务租约已失效')
            self.close_attempt(task['task_id'], seat['seat_id'], 'done', now)
            db.execute('INSERT INTO claims(id,kind,subject,text,payload_json,status,score_json,author_seat,task_id,'
                       'evidence_sha,created_at,tested_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                       (claim_id, 'interpretation', _unit_text(box), test['explanation'], C.canonical_json(test),
                        status, C.canonical_json(score), seat['seat_id'], task['task_id'], box['evidence_sha'], now, now))
        self.emit('verdict', '已完成私有锁箱评估', ref=task['task_id'])
        return self.task_get(task['task_id'])

    # ---------- 队列轮询 ----------
    def _meta(self, key: str, default: Any) -> Any:
        r = self.conn().execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        return _loads(r['value'], default) if r else default

    def _set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn().execute('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)',
                                (key, json.dumps(value, ensure_ascii=False, sort_keys=True)))
            self.conn().commit()

    def _seen(self, key: str) -> Optional[str]:
        r = self.conn().execute('SELECT status FROM seen WHERE key=?', (key,)).fetchone()
        return r['status'] if r else None

    def _mark(self, pairs: List[tuple]) -> None:
        if not pairs:
            return
        with self._lock:
            self.conn().executemany('INSERT OR REPLACE INTO seen(key,status) VALUES(?,?)', pairs)
            self.conn().commit()

    def poll_once(self, dist_db: Path, now: Optional[float] = None) -> int:
        """只读扫描 GPU 队列库，把行变化翻译成事件。首次只建基线，不回放历史。返回新事件数。"""
        now = now or time.time()
        self.expire_seats(now)
        self.expire_tasks(now)
        dist_db = Path(dist_db)
        if not dist_db.is_file():
            return 0
        try:
            uri = dist_db.resolve().as_uri() + '?mode=ro'
            conn = sqlite3.connect(uri, uri=True, timeout=5)
        except (sqlite3.Error, OSError, ValueError):
            return 0
        conn.row_factory = sqlite3.Row
        baseline = self._meta('poll_baseline', '0') == '0'
        try:
            tables = {r['name'] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            emitted = self._scan_tasks(conn, tables, baseline)
            emitted += self._scan_results(conn, tables, baseline)
            emitted += self._scan_census(conn, tables, baseline)
        except sqlite3.Error:
            return 0
        finally:
            conn.close()
        if baseline:
            self._set_meta('poll_baseline', '1')
        return emitted

    def _cursor(self, name: str) -> int:
        return int(self._meta('cursor_' + name, 0) or 0)

    _TASK_COLS = ('k.task_id,k.tm_id,k.status,k.node_id,k.shard,k.result_sha,k.note,'
                  't.name AS template_name,n.name AS node_name')
    _TASK_FROM = ('FROM tasks k LEFT JOIN templates t ON t.tm_id=k.tm_id '
                  'LEFT JOIN nodes n ON n.node_id=k.node_id WHERE ')
    _LEASE_COLS = 'lease_id,job_id,shard,node_id,status,note'
    _CRESULT_COLS = 'lease_id,job_id,shard,status,reviewed_by'

    def _changed(self, conn: sqlite3.Connection, select_from: str, keycol: str, name: str, prefix: str,
                 is_active, state_of) -> list:
        """上次看到时未终结、且当前状态已变的行。已领取的行变成完成时会离开 claimed 集合，
        所以不能按当前状态筛，要按 seen 表里记录的旧状态找。"""
        pending = [r['key'][len(prefix):] for r in self.conn().execute(
            'SELECT key,status FROM seen WHERE key LIKE ?', (prefix + '%',)).fetchall() if is_active(r['status'])]
        out = []
        for i in range(0, len(pending), 200):
            chunk = pending[i:i + 200]
            placeholders = ','.join('?' * len(chunk))
            for r in conn.execute(f'{select_from} {keycol} IN ({placeholders})', chunk).fetchall():
                if self._seen(prefix + r[name]) != state_of(r):
                    out.append(r)
        return out

    def _scan_tasks(self, conn: sqlite3.Connection, tables: set, baseline: bool) -> int:
        if 'tasks' not in tables:
            return 0
        cursor = self._cursor('tasks')
        rows = conn.execute('SELECT k.rowid AS rid,' + self._TASK_COLS + ' FROM tasks k '
                            'LEFT JOIN templates t ON t.tm_id=k.tm_id LEFT JOIN nodes n ON n.node_id=k.node_id '
                            'WHERE k.rowid>? ORDER BY k.rowid', (cursor,)).fetchall()
        emitted, marks = 0, []
        for r in rows:
            cursor = max(cursor, int(r['rid']))
            if baseline:
                marks.append(('task:' + r['task_id'], r['status']))
            else:
                emitted += bool(self._task_event(r))
        if marks:
            self._mark(marks)
        if not baseline:
            changed = self._changed(conn, 'SELECT ' + self._TASK_COLS + ' ' + self._TASK_FROM, 'k.task_id', 'task_id',
                                    'task:', lambda s: s in ('queued', 'claimed'), lambda r: r['status'])
            emitted += sum(bool(self._task_event(r)) for r in changed)
        self._set_meta('cursor_tasks', cursor)
        return emitted

    def _task_event(self, r: sqlite3.Row) -> bool:
        self._mark([('task:' + (r['task_id'] or ''), r['status'])])
        name = r['template_name'] or r['tm_id'] or ''
        shard = f' 分片 {r["shard"]}' if r['shard'] else ''
        who = r['node_name'] or r['node_id'] or '?'
        ref = r['task_id'] or ''
        status = r['status']
        if status == 'queued':
            self.emit('queued', f'入队：{name}{shard}', ref=ref)
        elif status == 'claimed':
            self.emit('claim', f'{who} 领取 {name}{shard}', actor=r['node_id'] or '', role='gpu_node', ref=ref)
        elif status == 'done':
            sha = (r['result_sha'] or '')[:12]
            self.emit('done', f'{who} 完成 {name}{shard} → 结果 {sha}', actor=r['node_id'] or '', role='gpu_node',
                      ref=ref, meta={'sha': r['result_sha']})
        elif status == 'failed':
            self.emit('fail', f'{who} 的任务失败：{name}{shard} {(r["note"] or "")[:160]}', actor=r['node_id'] or '',
                      role='gpu_node', ref=ref)
        elif status == 'expired':
            self.emit('expire', f'租约到期：{name}{shard}（{who}）', ref=ref)
        else:
            return False
        return True

    def _scan_results(self, conn: sqlite3.Connection, tables: set, baseline: bool) -> int:
        emitted = 0
        if 'results' in tables:
            cursor = self._cursor('results')
            for r in conn.execute('SELECT rowid AS rid,sha,tm_id,model_id,kind,size FROM results WHERE rowid>? ORDER BY rowid',
                                  (cursor,)).fetchall():
                cursor = max(cursor, int(r['rid']))
                if not baseline:
                    self.emit('upload', f'结果入库 {r["sha"][:12]}（{r["tm_id"]} · {r["model_id"]} · {r["kind"]} · '
                                        f'{int(r["size"] or 0) // 1024} KB）', ref=r['sha'], meta={'sha': r['sha']})
                    emitted += 1
            self._set_meta('cursor_results', cursor)
        if 'audits' in tables:
            cursor = self._cursor('audits')
            label = {'passed': '审计通过', 'rejected': '审计驳回', 'needs_rerun': '审计要求重跑'}
            for r in conn.execute('SELECT rowid AS rid,result_sha,status,note FROM audits WHERE rowid>? ORDER BY rowid',
                                  (cursor,)).fetchall():
                cursor = max(cursor, int(r['rid']))
                if not baseline:
                    self.emit('verdict', f'{label.get(r["status"], "审计")}：结果 {r["result_sha"][:12]} {(r["note"] or "")[:160]}',
                              role='auditor', ref=r['result_sha'],
                              meta={'sha': r['result_sha'], 'status': r['status'], 'scope': 'fact_layer'})
                    emitted += 1
            self._set_meta('cursor_audits', cursor)
        return emitted

    @staticmethod
    def _lease_active(state: str) -> bool:
        return state == 'claimed'

    @staticmethod
    def _cresult_state(r: sqlite3.Row) -> str:
        return f'{r["status"]}:{r["reviewed_by"] or ""}'

    @classmethod
    def _cresult_active(cls, state: str) -> bool:
        status, _, reviewer = state.partition(':')
        return not (status in ('accepted', 'rejected') and reviewer)

    def _scan_census(self, conn: sqlite3.Connection, tables: set, baseline: bool) -> int:
        emitted = 0
        if 'census_leases' in tables:
            cursor = self._cursor('census_leases')
            rows = conn.execute(f'SELECT rowid AS rid,{self._LEASE_COLS} FROM census_leases WHERE rowid>? ORDER BY rowid',
                                (cursor,)).fetchall()
            marks = []
            for r in rows:
                cursor = max(cursor, int(r['rid']))
                if baseline:
                    marks.append(('census:' + r['lease_id'], r['status']))
                else:
                    self._census_event(r)
                    emitted += 1
            if marks:
                self._mark(marks)
            if not baseline:
                changed = self._changed(conn, f'SELECT {self._LEASE_COLS} FROM census_leases WHERE ', 'lease_id',
                                        'lease_id', 'census:', self._lease_active, lambda r: r['status'])
                for r in changed:
                    self._census_event(r)
                    emitted += 1
            self._set_meta('cursor_census_leases', cursor)
        if 'census_results' in tables:
            cursor = self._cursor('census_results')
            rows = conn.execute(f'SELECT rowid AS rid,{self._CRESULT_COLS} FROM census_results WHERE rowid>? ORDER BY rowid',
                                (cursor,)).fetchall()
            marks = []
            for r in rows:
                cursor = max(cursor, int(r['rid']))
                if baseline:
                    marks.append(('census_result:' + r['lease_id'], self._cresult_state(r)))
                else:
                    self._census_verdict(r)
                    emitted += 1
            if marks:
                self._mark(marks)
            if not baseline:
                changed = self._changed(conn, f'SELECT {self._CRESULT_COLS} FROM census_results WHERE ', 'lease_id',
                                        'lease_id', 'census_result:', self._cresult_active, self._cresult_state)
                for r in changed:
                    self._census_verdict(r)
                    emitted += 1
            self._set_meta('cursor_census_results', cursor)
        return emitted

    def _census_event(self, r: sqlite3.Row) -> None:
        self._mark([('census:' + r['lease_id'], r['status'])])
        who, where = r['node_id'] or '?', f'普查 {r["job_id"]} 分片 {r["shard"]}'
        if r['status'] == 'claimed':
            self.emit('claim', f'{who} 领取 {where}', actor=r['node_id'] or '', role='gpu_node', ref=r['lease_id'])
        elif r['status'] == 'done':
            self.emit('done', f'{who} 完成 {where}', actor=r['node_id'] or '', role='gpu_node', ref=r['lease_id'])
        elif r['status'] in ('failed', 'rejected'):
            self.emit('fail', f'{where} 未通过：{(r["note"] or "")[:160]}', actor=r['node_id'] or '', role='gpu_node',
                      ref=r['lease_id'])
        elif r['status'] == 'expired':
            self.emit('expire', f'租约到期：{where}', ref=r['lease_id'])

    def _census_verdict(self, r: sqlite3.Row) -> None:
        self._mark([('census_result:' + r['lease_id'], self._cresult_state(r))])
        where = f'普查 {r["job_id"]} 分片 {r["shard"]}'
        text = {'accepted': f'中心逐项校验通过：{where}（只说明可合并，不是证据晋级）',
                'rejected': f'中心逐项校验驳回：{where}',
                'disputed': f'双节点复算不一致：{where}，暂不合并，等待复核'}.get(r['status'], f'{where}：{r["status"]}')
        self.emit('verdict', text, role='auditor', ref=r['lease_id'],
                  meta={'status': r['status'], 'scope': 'fact_layer'})

    # ---------- 计数 ----------
    def counts(self, now: Optional[float] = None) -> dict:
        now = now or time.time()
        c = self.conn()
        out = {'events': self.last_event_id(),
               'tasks': dict(c.execute('SELECT status,COUNT(*) AS n FROM tasks GROUP BY status').fetchall()),
               'claims': dict(c.execute('SELECT status,COUNT(*) AS n FROM claims GROUP BY status').fetchall())}
        seats = self.seats(now)
        out['online_seats'] = sum(1 for s in seats if s['online'])
        out['seats_by_role'] = {}
        for s in seats:
            if s['online']:
                out['seats_by_role'][s['role']] = out['seats_by_role'].get(s['role'], 0) + 1
        return out


# ---------- 模块级单例 ----------

_store: Optional[FleetStore] = None
_store_lock = threading.Lock()
_poll_lock = threading.Lock()
_last_poll = [0.0]
_poller: List[threading.Thread] = []
_poll_stop = threading.Event()
_last_say: Dict[str, float] = {}


def set_store(store: Optional[FleetStore]) -> None:
    """测试或嵌入方注入自定义存储；传 None 恢复缺省。被替换的存储会关闭全部连接。"""
    global _store
    old, _store = _store, store
    if old is not None and old is not store:
        old.close()


def _dist_db_path() -> Path:
    env = os.environ.get('AI2050_FLEET_DIST_DB')
    if env:
        return Path(env)
    import distributed_service as D
    return Path(D._DATA_DIR) / 'dist.sqlite3'


def store() -> FleetStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                env = os.environ.get('AI2050_FLEET_DB')
                if env:
                    path = Path(env)
                else:
                    import distributed_service as D
                    path = Path(D._DATA_DIR) / 'fleet.sqlite3'
                _store = FleetStore(path)
    return _store


def maybe_poll(force: bool = False) -> None:
    """按 POLL_INTERVAL 节流地扫描一次 GPU 队列；任何失败都不影响调用方。"""
    now = time.time()
    if not force and now - _last_poll[0] < POLL_INTERVAL:
        return
    if not _poll_lock.acquire(blocking=False):
        return
    try:
        store().poll_once(_dist_db_path(), now)
        _last_poll[0] = now
    except Exception:
        pass
    finally:
        _poll_lock.release()


def start_poller() -> None:
    """启动只读轮询线程（幂等）。stop_poller() 之后可以再次启动。"""
    if _poller:
        return
    _poll_stop.clear()

    def run() -> None:
        while not _poll_stop.is_set():
            maybe_poll(force=True)
            if _poll_stop.wait(POLL_INTERVAL):
                break

    t = threading.Thread(target=run, name='fleet-poller', daemon=True)
    t.start()
    _poller.append(t)


def stop_poller(timeout: float = 10.0) -> None:
    """停止轮询线程并关闭参与层连接（中心 shutdown 时调用）。之后可以再次 start_poller()。"""
    _poll_stop.set()
    for t in list(_poller):
        t.join(timeout=timeout)
    _poller.clear()
    global _store
    old, _store = _store, None
    if old is not None:
        old.close()


# ---------- 鉴权 ----------

class _Auth:
    """缺省实现复用已有的节点令牌与管理员会话；测试可整体替换。"""

    @staticmethod
    def node(x_node_token: str) -> dict:
        return dict(services()._auth_node(x_node_token))

    @staticmethod
    def user(authorization: str) -> dict:
        from shared.dist_protocol import accounts as A
        try:
            return A.require_user(services()._db(), authorization)
        except A.AuthError as exc:
            raise HTTPException(exc.status, exc.message) from exc

    @staticmethod
    def active_user(user_id: str) -> bool:
        return services()._db().execute('SELECT 1 FROM users WHERE user_id=? AND disabled=0',
                                        (user_id,)).fetchone() is not None

    @staticmethod
    def is_admin(x_admin_token: str, authorization: str) -> bool:
        from shared.dist_protocol import accounts as A
        D = services()
        try:
            D._auth_admin(x_admin_token)
            return True
        except Exception:
            pass
        try:
            return A.require_user(D._db(), authorization)['role'] == 'admin'
        except Exception:
            return False


_auth = _Auth()


def _participant(token: str) -> dict:
    if token.startswith('flp_'):
        if not external_enabled():
            raise HTTPException(403, '外部参与尚未开放')
        invite = store().conn().execute('SELECT * FROM fleet_invites WHERE token_hash=?', (F.token_hash(token),)).fetchone()
        if (not invite or invite['revoked_at'] is not None or invite['expires_at'] <= time.time()
                or not _auth.active_user(invite['account'])):
            raise HTTPException(401, '参与凭据无效、过期或已撤销')
        return dict(invite, node_id=invite['invite_id'], principal='account:' + invite['account'], invited=True)
    node = _auth.node(token)
    if not _trusted_node(node['node_id']):
        raise HTTPException(403, '参与层需要可信节点或受邀账户凭据')
    owner = node.get('owner_user_id')
    return dict(node, principal=f'account:{owner}' if owner else f'node:{node["node_id"]}', invited=False,
                seat_quota=12, lease_quota=3)


def _seat(x_node_token: str, seat_id: str) -> dict:
    participant = _participant(x_node_token)
    seat = store().seat_get(seat_id)
    if not seat:
        raise HTTPException(404, 'seat not found')
    if seat['node_id'] != participant['node_id']:
        raise HTTPException(403, 'seat belongs to another node token')
    return dict(participant, **seat)


def _require_admin(x_admin_token: str, authorization: str) -> str:
    if not _auth.is_admin(x_admin_token, authorization):
        raise HTTPException(401, '需要管理令牌或管理员会话')
    return 'admin'


def external_enabled() -> bool:
    return os.environ.get('AI2050_FLEET_EXTERNAL_PARTICIPATION') == '1'


def _trusted_node(node_id: str) -> bool:
    return bool(node_id) and node_id in os.environ.get('AI2050_FLEET_TRUSTED_NODES', '').split(',')


def _publication(task_id: str) -> Optional[dict]:
    row = store().conn().execute('SELECT card_json FROM publications WHERE task_id=?', (task_id,)).fetchone()
    return _loads(row['card_json'], None) if row else None


def _public_task(task: dict, card: dict) -> dict:
    return {key: task[key] for key in ('task_id', 'kind', 'status', 'contract_id')} | card


def _public_tasks(status='', kind='', limit=200) -> List[dict]:
    rows = store().conn().execute(
        'SELECT t.*, p.card_json FROM tasks t JOIN publications p USING(task_id) '
        "WHERE (?='' OR t.status=?) AND (?='' OR t.kind=?) ORDER BY t.rowid DESC LIMIT ?",
        (status, status, kind, kind, limit))
    return [_public_task(store()._task(row), _loads(row['card_json'], {})) for row in rows]


def _public_events(rows: List[dict]) -> List[dict]:
    result = []
    labels = {'propose': '任务登记', 'claim': '任务已认领', 'expire': '租约到期',
              'verdict': '已有检验进展', 'fail': '任务结束并保留失败记录', 'note': '任务已更新'}
    for row in rows:
        card = _publication(row['ref']) if row['kind'] in labels else None
        if card:
            result.append({key: row[key] for key in ('id', 'ts', 'kind', 'ref')} |
                          {'text': f'{labels[row["kind"]]} · {card["title"]}', 'role': '', 'meta': {}})
    return result


def _public_counts() -> dict:
    rows = store().conn().execute('SELECT t.status, COUNT(*) n FROM tasks t JOIN publications USING(task_id) GROUP BY t.status')
    return {'tasks': {row['status']: row['n'] for row in rows}, 'claims': {}, 'online_seats': 0, 'seats_by_role': {}}


def _task_packet(task_id: str) -> Optional[dict]:
    row = store().conn().execute('SELECT packet_json FROM fleet_task_material WHERE task_id=?', (task_id,)).fetchone()
    return _loads(row[0], None) if row else None


def _require_task_access(seat: dict, task: dict) -> None:
    if seat['invited'] and (not _publication(task['task_id']) or not _task_packet(task['task_id'])):
        raise HTTPException(404, 'task not found')


def _require_task_role(seat: dict, task: dict) -> None:
    if task['kind'] not in F.TASK_ROLES.get(seat['role'], ()):
        raise HTTPException(403, '该角色无权执行此类任务')


def _check_invite_current(seat: dict) -> None:
    if seat['invited'] and not store().conn().execute(
        'SELECT 1 FROM fleet_invites WHERE invite_id=? AND revoked_at IS NULL AND expires_at>?',
        (seat['node_id'], time.time())).fetchone():
        raise HTTPException(401, '参与凭据无效、过期或已撤销')


def _lockbox_metadata(record: dict) -> dict:
    return {key: record[key] for key in ('schema', 'heldout_set', 'evidence_sha', 'method')}


def _work_link(task_id: str) -> Optional[dict]:
    row = store().conn().execute('SELECT * FROM work_links WHERE fleet_task_id=?', (task_id,)).fetchone()
    if not row:
        return None
    db = services()._db()
    queued = db.execute('SELECT status,result_sha,research_ref_json FROM tasks WHERE task_id=? AND work_unit_id=?',
                        (row['queue_task_id'], row['work_unit_id'])).fetchone()
    if not queued:
        return dict(row) | {'status': 'missing_queue_record'}
    ref = _loads(queued['research_ref_json'], {})
    if ref.get('fleet_task_id') != task_id:
        return dict(row) | {'status': 'identity_mismatch'}
    link = dict(row) | {'status': queued['status'], 'audit': 'pending'}
    if queued['result_sha']:
        result = db.execute('SELECT kind,design_sha,summary_json FROM results WHERE sha=?', (queued['result_sha'],)).fetchone()
        expected = ('work_unit_id', 'contract_id', 'contract_sha256', 'model_snapshot_id', 'tokenizer_sha256', 'split_id', 'precision', 'seed')
        stamp = _loads(result['summary_json'], {}).get('_research_work_unit', {}) if result else {}
        if (not result or result['design_sha'] != ref['template_design_sha']
                or any(stamp.get(key) != ref.get(key) for key in expected)):
            return link | {'audit': 'result_identity_mismatch'}
        if result['kind'] != 'real':
            return link | {'result_sha': queued['result_sha'], 'audit': 'ineligible_result_kind'}
        audit = db.execute('SELECT status FROM audits WHERE result_sha=?', (queued['result_sha'],)).fetchone()
        return link | {'result_sha': queued['result_sha'], 'audit': audit['status'] if audit else 'pending'}
    return link


def _private_task(task: dict) -> dict:
    evidence = [dict(row) for row in store().conn().execute(
        'SELECT run_id,receipt_sha,case_id,replay_name FROM archive_links WHERE fleet_task_id=? ORDER BY run_id,case_id',
        (task['task_id'],))]
    for row in evidence:
        if row['replay_name']:
            row['replay_url'] = '/api/fleet/tasks/' + task['task_id'] + '/replay?' + urlencode(
                {'run_id': row['run_id'], 'case_id': row['case_id']})
    claim_key = (task.get('result') or {}).get('claim_id')
    claim = store().claim_get(claim_key) if claim_key else None
    conclusion = ({'claim_id': claim['id'], 'status': claim['status'], 'note': claim['adjudication_note']}
                  if claim else None)
    binding = store().conn().execute('SELECT fleet_task_id,review_card_id,spec_json FROM work_unit_specs '
                                     'WHERE fleet_task_id=? OR review_card_id=?', (task['task_id'], task['task_id'])).fetchone()
    supplement = None
    if binding:
        supplement = {'proposal_id': binding['fleet_task_id'], 'review_card_id': binding['review_card_id'],
                      'spec': _loads(binding['spec_json'], {})}
    work_unit = _work_link(binding['fleet_task_id'] if binding else task['task_id'])
    db = store().conn()
    attempts = [dict(row) for row in db.execute('SELECT * FROM fleet_attempts WHERE task_id=? ORDER BY generation',
                                               (task['task_id'],))]
    receipt = db.execute('SELECT * FROM fleet_receipts WHERE task_id=?', (task['task_id'],)).fetchone()
    recomputations = [_loads(row[0], {}) for row in db.execute(
        'SELECT receipt_json FROM fleet_recomputations WHERE task_id=?', (task['task_id'],))]
    return dict(task, evidence=evidence, work_unit=work_unit, work_unit_supplement=supplement, conclusion=conclusion,
                dependencies=store().dependencies(task['task_id']), attempts=attempts,
                submission_receipt=dict(receipt) if receipt else None, recomputations=recomputations,
                external_eligible=bool(_task_packet(task['task_id'])))


def _require_replication(contract: dict) -> None:
    from shared.dist_protocol.test_archive import file_sha

    rule = contract.get('replication') or {}
    task_ids, metric, tolerance = rule.get('task_ids'), rule.get('metric'), rule.get('tolerance')
    if (not isinstance(task_ids, list) or len(task_ids) != 3 or any(not isinstance(t, str) for t in task_ids)
            or len(set(task_ids)) != 3 or not isinstance(metric, str) or not metric
            or not C._bounded_number(tolerance) or tolerance < 0):
        raise HTTPException(409, '机制裁决需要事前冻结原始运行及两次独立复验和数值容差')
    D = services()
    db = D._db()
    nodes, designs, hashes, values = set(), set(), set(), []
    for task_id in task_ids:
        link = _work_link(task_id)
        if not link or link.get('status') != 'done' or link.get('audit') != 'passed' or not link.get('result_sha'):
            raise HTTPException(409, '至少一份独立 Work Unit 未完成审计')
        queue = db.execute('SELECT node_id,claimed_at,shard,research_ref_json FROM tasks WHERE task_id=?',
                           (link['queue_task_id'],)).fetchone()
        result = db.execute('SELECT summary_json FROM results WHERE sha=?', (link['result_sha'],)).fetchone()
        if not queue or not queue['node_id'] or not queue['claimed_at']:
            raise HTTPException(409, '缺少真实的节点租约')
        sha = link['result_sha']
        path = D._DATA_DIR / 'objects' / sha[:2] / sha
        if not path.is_file() or file_sha(path) != sha:
            raise HTTPException(409, '复验的结果文件缺失或校验失败')
        hashes.add(sha)
        nodes.add(queue['node_id'])
        scope = _loads(queue['research_ref_json'], {})
        fields = ('contract_sha256', 'template_design_sha', 'case_family_id', 'model_snapshot_id',
                  'tokenizer_sha256', 'precision', 'split_id', 'seed', 'capture_tier')
        designs.add(tuple(scope.get(key) for key in fields) + (queue['shard'],))
        found, value = C._dig(_loads(result['summary_json'], {}), metric)
        if not found or not C._bounded_number(value):
            raise HTTPException(409, '复验缺少冻结指标')
        values.append(value)
    if len(nodes) != 3 or len(hashes) != 3 or len(designs) != 1 or max(values) - min(values) > tolerance:
        raise HTTPException(409, '独立节点、冻结配置或预注册容差未通过')


# ---------- 请求模型 ----------

class SeatIn(BaseModel):
    label: str = Field(min_length=1, max_length=64)
    role: str = Field(pattern='^(planner|analyst|redteam|observer)$')
    provider: str = Field(default='', max_length=64)
    model: str = Field(default='', max_length=64)
    prompt_version: str = Field(default='', max_length=64)


class SeatBeat(BaseModel):
    status: str = Field(default='idle', pattern='^(idle|working|reviewing)$')
    busy_task_id: str = Field(default='', max_length=40)


class TaskIn(BaseModel):
    kind: str = Field(pattern='^(analysis|redteam|interpretation|gpu_request)$')
    title: str = Field(min_length=1, max_length=200)
    spec: dict = Field(default_factory=dict)
    contract: dict = Field(default_factory=dict)
    seat_id: str = Field(default='', max_length=40)
    phase: str = Field(default='', max_length=100)
    depends_on: list[str] = Field(default_factory=list, max_length=30)


class SeatOnly(BaseModel):
    seat_id: str = Field(min_length=1, max_length=40)
    lease_id: int | None = Field(default=None, ge=0)


class CompleteIn(SeatOnly):
    status: str = Field(pattern='^(done|failed)$')
    result: Optional[dict] = None
    note: str = Field(default='', max_length=2000)


class TaskBatch(F.StrictModel):
    tasks: list[dict] = Field(min_length=1, max_length=100)


class RecomputeIn(F.StrictModel):
    seat_id: str = Field(min_length=1, max_length=40)
    value: float = Field(ge=-1e20, le=1e20, allow_inf_nan=False)


class SayIn(BaseModel):
    seat_id: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class AdjudicateIn(BaseModel):
    decision: str = Field(pattern='^(accepted|rejected|bounded_rejected)$')
    note: str = Field(default='', max_length=2000)


class PublicCardIn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str = Field(min_length=1, max_length=200)
    domain: str = Field(pattern='^(goodfire|colour_memory)$')
    goal: str = Field(min_length=1, max_length=1000)
    method: str = Field(min_length=1, max_length=2000)
    result: str = Field(default='', max_length=2000)
    limits: str = Field(default='', max_length=2000)
    novelty: str = Field(min_length=1, max_length=2000)


class ArchiveEvidenceIn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str = Field(min_length=1, max_length=128)
    receipt_sha: str = Field(pattern='^[a-f0-9]{64}$')
    case_id: str = Field(min_length=1, max_length=240)
    replay_name: str = Field(default='', max_length=400)


class WorkUnitSupplementIn(BaseModel):
    model_config = ConfigDict(extra='forbid')
    review_card_id: str = Field(pattern='^FT-[A-F0-9]{8}$')
    expected_contract_id: str = Field(min_length=1, max_length=100)
    work_unit_assets_reviewed_open: bool
    work_unit: dict


def _validate_contract(kind: str, contract: dict) -> List[str]:
    errors = [f'contract.{k} 必须是非空文本' for k in CONTRACT_FIELDS
              if not isinstance(contract.get(k), str) or not contract[k].strip()]
    if kind == 'interpretation' and not str(contract.get('heldout_set') or '').strip():
        errors.append('解释检验任务的 contract 必须指定 heldout_set')
    if kind == 'redteam' and not str(contract.get('target_claim') or '').strip():
        errors.append('红队任务的 contract 必须指定 target_claim')
    rule = contract.get('rule')
    if rule is not None and not (isinstance(rule, dict) and isinstance(rule.get('path'), str)
                                 and isinstance(rule.get('op'), str) and rule['op'] in C.OPS
                                 and C._bounded_number(rule.get('value'))):
        errors.append('contract.rule 需要 {path, op, value}')
    return errors


def _unit_text(heldout: dict) -> str:
    return f'{heldout.get("model")} {json.dumps(heldout.get("unit"), ensure_ascii=False, sort_keys=True)}'


def _replay_data(task: dict) -> tuple[F.ReplayRule, object, float]:
    rule = F.ReplayRule.model_validate(task['contract']['archive_recompute'])
    receipt = E.verified_receipt(rule.run_id, rule.receipt_sha)
    values, expected = F.replay_value(rule, E.case(receipt, rule.case_id))
    return rule, values, expected


def _contract_for_task(body: TaskIn) -> dict:
    errors = _validate_contract(body.kind, body.contract)
    if not _clean_text(body.title, 200).strip():
        errors.append('title 必须包含可显示内容')
    if errors:
        raise HTTPException(422, {'message': '合同不完整', 'errors': errors})
    if len(set(body.depends_on)) != len(body.depends_on):
        raise HTTPException(422, '前置任务 ID 不应重复')
    if any(not store().task_get(dep) for dep in body.depends_on):
        raise HTTPException(409, '前置任务须已登记')
    contract = dict(body.contract)
    if body.kind == 'interpretation':
        box_id = contract['heldout_set']
        box = store().heldout_get(box_id) if isinstance(box_id, str) else None
        if not box or box.get('schema') != C.SCHEMA_PRIVATE:
            raise HTTPException(409, '新检验需要私有 v2 锁箱')
        if contract.get('heldout_version', box['evidence_sha']) != box['evidence_sha']:
            raise HTTPException(409, '锁箱版本不匹配')
        contract['heldout_version'] = box['evidence_sha']
    elif body.kind == 'redteam':
        target = contract['target_claim']
        if not isinstance(target, str) or not store().claim_get(target):
            raise HTTPException(409, '红队任务须绑定已有主张')
    if 'archive_recompute' in contract:
        if body.kind != 'analysis':
            raise HTTPException(422, '档案复算规则只适用于分析任务')
        try:
            rule, _, _ = _replay_data({'contract': contract})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not isinstance(contract.get('archive_runs'), list) or rule.run_id not in contract['archive_runs']:
            raise HTTPException(422, '复算档案须列入冻结证据范围')
        contract['archive_recompute'] = rule.model_dump()
    # Reject NaN/Infinity and bound payloads before they become persistent.
    try:
        size = len(json.dumps([body.spec, contract], ensure_ascii=False, allow_nan=False).encode())
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, '任务需为有限的有效 JSON') from exc
    if size > 64 * 1024:
        raise HTTPException(413, '任务合同和配置超过大小限制')
    return contract


def _check_refutation(refutation: dict, target: dict) -> Optional[str]:
    if refutation.get('schema') != 'refutation.v2':
        return None
    reference = refutation.get('evidence')
    if (not isinstance(reference, dict) or set(reference) != {'run_id', 'receipt_sha', 'artifact', 'case_id'}
            or any(not isinstance(value, str) or not 0 < len(value) <= 400 for value in reference.values())):
        raise HTTPException(422, '反例须引用档案回执、逐题 ID 和可复核产物')
    original = store().task_get(target['task_id'])
    if not original:
        raise HTTPException(422, '目标主张没有冻结的任务合同')
    receipt = E.verified_receipt(reference['run_id'], reference['receipt_sha'])
    row = E.case(receipt, reference['case_id'])
    path = E.artifact(receipt, reference['artifact'], 'evidence', 256 * 1024)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, '反例产物须为结构化 JSON') from exc
    if (not isinstance(data, dict) or data.get('schema') != 'fleet_counterexample.v1'
            or data.get('target_claim') != target['id'] or data.get('contract_id') != original['contract_id']
            or data.get('case_id') != row['case_id'] or data.get('criterion') != original['contract']['fail_criteria']
            or not isinstance(data.get('measurements'), dict) or not data['measurements']):
        raise HTTPException(422, '反例产物未绑定到原主张、判据和原题')
    return receipt['receipt_sha256']


def _complete_task(task: dict, body: CompleteIn, seat: dict) -> Dict[str, Any]:
    kind, result = task['kind'], body.result or {}
    verdict: Dict[str, Any] = {'verdict': 'pending_review'}
    claim: Optional[dict] = None
    if body.status == 'done' and kind == 'interpretation':
        test = result.get('test') if isinstance(result, dict) else None
        if (not isinstance(test, dict) or set(test) != {'schema', 'explanation', 'program'}
                or test['schema'] != C.SCHEMA_EXECUTABLE or not isinstance(test['explanation'], str)
                or not 0 < len(test['explanation'].strip()) <= MAX_TEXT):
            raise HTTPException(422, '解释检验须提交 interpretation_test.v2 白名单程序和说明')
        heldout = store().heldout_get(task['contract'].get('heldout_set', ''))
        if not heldout or heldout['evidence_sha'] != task['contract'].get('heldout_version'):
            raise HTTPException(409, '任务须绑定已冻结的私有锁箱版本')
        try:
            return store().evaluate(task, seat, test, heldout)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    elif body.status == 'done' and kind == 'redteam':
        refutation = result.get('refutation') if isinstance(result, dict) else None
        if not isinstance(refutation, dict) or not isinstance(refutation.get('counterexample'), str) or not refutation['counterexample'].strip():
            raise HTTPException(422, '请提交 counterexample')
        if refutation.get('target_claim') != task['contract'].get('target_claim'):
            raise HTTPException(422, '反例目标与冻结任务不一致')
        target = store().claim_get(refutation['target_claim'])
        if not target:
            raise HTTPException(404, 'target_claim 不存在')
        if seat['invited']:
            if (refutation.get('schema') != 'refutation.v2'
                    or refutation.get('evidence') not in _task_packet(task['task_id'])['counterexamples']):
                raise HTTPException(422, '受邀反例必须引用已审核的结构化材料')
        verified = _check_refutation(refutation, target)
        claim = store().claim_create('refutation' if verified else 'comment', target['subject'],
                                     refutation['counterexample'][:MAX_TEXT], refutation, seat['seat_id'], task['task_id'],
                                     evidence_sha=verified or '')
        verdict = {'verdict': 'counterexample_for_review' if verified else 'comment', 'target_claim': target['id']}
        verdict_text = '有可核对产物的反例待审' if verified else '评论已登记'
    elif body.status == 'done' and kind == 'analysis':
        verdict = dict(C.evaluate_rule(task['contract'].get('rule'), result), pending_review=True)
        if 'archive_recompute' in task['contract']:
            try:
                rule, _, expected = _replay_data(task)
                matched = abs(F.number(result.get('value')) - expected) <= rule.tolerance
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            verdict = {'verdict': 'passed' if matched else 'failed', 'pending_review': True}
        verdict_text = {'passed': '机器规则通过（仍待人工审阅）', 'failed': '机器规则未通过',
                        'inconclusive': '等待人工审阅'}[verdict['verdict']]
        if 'reason' in verdict:
            verdict_text += f'：{verdict["reason"]}'
        evidence = _private_task(task)['evidence']
        if evidence:
            claim = store().claim_create('analysis', task['title'], task['contract']['hypothesis'], {},
                                         seat['seat_id'], task['task_id'], evidence_sha=evidence[0]['receipt_sha'])
    elif body.status == 'done' and kind == 'gpu_request':
        raise HTTPException(409, 'GPU 完成状态来自中心 Work Unit 与结果回执')
    payload = {'result': result, 'verdict': verdict, 'claim_id': claim['id'] if claim else ''}
    done = store().task_complete(task['task_id'], seat['seat_id'], body.status, payload, body.note)
    if not done:
        raise HTTPException(409, 'task is not claimed by this seat')
    if body.status == 'done':
        store().emit('verdict', f'{task["title"]}：{verdict_text}', actor=seat['seat_id'], role=seat['role'],
                     ref=task['task_id'], meta={'verdict': verdict.get('verdict'), 'claim_id': claim['id'] if claim else ''})
    else:
        store().emit('fail', f'{task["title"]}：任务失败 {(body.note or "")[:160]}', actor=seat['seat_id'],
                     role=seat['role'], ref=task['task_id'])
    return done


# ---------- 只读投影 ----------

def registry_projection() -> dict:
    """Only read a separately approved export from the data directory."""
    path = _dist_db_path().parent / 'fleet-public-registry.json'
    try:
        row = store().conn().execute('SELECT snapshot_json FROM fleet_public_snapshot WHERE id=1').fetchone()
        if row:
            data = json.loads(row[0])
        else:
            if path.is_symlink() or path.stat().st_size > 128 * 1024:
                raise ValueError('invalid public registry file')
            data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('schema') != 'fleet_public_registry.v1' or not isinstance(data.get('version'), str):
            raise ValueError('invalid public registry schema')
        project = data.get('project', {})
        dead = [{k: row[k] for k in ('id', 'name', 'status_reason', 'reopen_criteria') if isinstance(row.get(k), str)}
                for row in data.get('bounded_rejected', []) if isinstance(row, dict)]
        return {'available': True, 'version': data['version'], 'bounded_rejected': dead,
                'project': {k: project[k] for k in ('strategy', 'current_bottleneck', 'next_decision')
                            if isinstance(project.get(k), str)}}
    except (OSError, ValueError, TypeError, AttributeError):
        return {'available': False, 'note': '尚未发布 Registry 快照'}


def nodes_online() -> List[dict]:
    """在线 GPU 节点的公开信息（不含令牌）。"""
    path = _dist_db_path()
    if not path.is_file():
        return []
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        cols = {r['name'] for r in conn.execute('PRAGMA table_info(nodes)')}
        extra = [c for c in ('vram_total_mb', 'vram_free_mb') if c in cols]
        q = 'SELECT node_id,name,gpu,model,dtype,last_seen' + (',' + ','.join(extra) if extra else '') + \
            ' FROM nodes WHERE last_seen>=? ORDER BY last_seen DESC LIMIT 100'
        return [dict(r) for r in conn.execute(q, (time.time() - SEAT_ONLINE_WINDOW,)).fetchall()]
    except (sqlite3.Error, OSError, ValueError):
        return []
    finally:
        try:
            conn.close()
        except Exception:
            pass


@router.get('/state')
def state() -> dict:
    maybe_poll()
    s = store()
    return {'schema': 'fleet_state.v1', 'server_time': time.time(), 'lease_hours': round(TASK_LEASE_SECONDS / 3600.0, 2),
            'say_min_interval': SAY_MIN_INTERVAL, 'task_kinds': list(TASK_KINDS), 'roles': list(ROLES),
            'counts': _public_counts(), 'registry': registry_projection(), 'external_participation': external_enabled()}


@router.get('/events')
def events(since_id: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1, le=500),
           kinds: str = Query(default='')) -> dict:
    maybe_poll()
    kind_list = [k for k in kinds.split(',') if k] or None
    return {'events': _public_events(store().events(since_id, limit, kind_list)), 'last_id': store().last_event_id()}


@router.get('/stream')
async def stream(request: Request, since_id: int = Query(default=0, ge=0)) -> StreamingResponse:
    """SSE：先补发 since_id 之后的事件，再持续推送。每 15 秒发一条注释心跳。"""
    maybe_poll()

    async def gen():
        last = since_id
        idle = 0.0
        while True:
            if await request.is_disconnected():
                break
            rows = store().events(last, 200)
            for r in _public_events(rows):
                yield f'id: {r["id"]}\ndata: {json.dumps(r, ensure_ascii=False)}\n\n'
            if rows:
                last = int(rows[-1]['id'])
                idle = 0.0
            else:
                idle += 1.0
            if idle >= 15.0:
                idle = 0.0
                yield ': ping\n\n'
            await asyncio.sleep(1.0)

    return StreamingResponse(gen(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@router.post('/events', status_code=201)
def say(b: SayIn, x_node_token: str = Header(default='')) -> dict:
    seat = _seat(x_node_token, b.seat_id)
    text = _clean_text(b.text).strip()
    if not text:
        raise HTTPException(422, 'text 不能为空')
    with store()._lock:
        _check_invite_current(seat)
        now = time.time()
        if now - _last_say.get(seat['seat_id'], 0.0) < SAY_MIN_INTERVAL:
            raise HTTPException(429, f'发言间隔至少 {SAY_MIN_INTERVAL:.0f} 秒')
        _last_say[seat['seat_id']] = now
        eid = store().emit('say', text, actor=seat['seat_id'], role=seat['role'])
        current = store().seat_get(seat['seat_id'])
        store().seat_touch(seat['seat_id'], current['status'], current['busy_task_id'] or '')
    return {'id': eid}


@router.post('/seats', status_code=201)
def seat_create(b: SeatIn, x_node_token: str = Header(default='')) -> dict:
    node = _participant(x_node_token)
    store().rate(node['principal'], 'seats')
    if node['invited'] and b.role != node['role']:
        raise HTTPException(403, '席位角色须与邀请码绑定角色一致')
    with store().write():
        _check_invite_current(node)
        seat = store().seat_create(node['node_id'], _clean_text(b.label, 64), b.role, _clean_text(b.provider, 64),
                                   _clean_text(b.model, 64), _clean_text(b.prompt_version, 64),
                                   quota=node['seat_quota'])
        store().emit('join', f'席位 {seat["label"]} 加入（{seat["role"]}）', actor=seat['seat_id'], role=seat['role'])
    return seat


@router.post('/invitations', status_code=201)
def invite_create(b: F.InviteIn, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    if not _auth.active_user(b.account):
        raise HTTPException(404, '受邀账户不存在或已停用')
    if b.lease_quota > b.seat_quota:
        raise HTTPException(422, '租约配额不能超过席位配额')
    now = time.time()
    identifier = 'INV-' + uuid.uuid4().hex
    code = secrets.token_urlsafe(32)
    expires_at = now + b.expires_in_hours * 3600
    with store().write() as db:
        expired = db.execute('SELECT invite_id FROM fleet_invites WHERE account=? AND role=? '
                             'AND revoked_at IS NULL AND expires_at<=?', (b.account, b.role, now)).fetchall()
        for previous in expired:
            _revoke_invite(db, previous['invite_id'], now)
        try:
            db.execute('INSERT INTO fleet_invites(invite_id,account,role,secret_hash,expires_at,seat_quota,lease_quota)'
                       ' VALUES(?,?,?,?,?,?,?)', (identifier, b.account, b.role, F.token_hash(code), expires_at,
                                                   b.seat_quota, b.lease_quota))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, '该账户及角色已有有效邀请') from exc
    return {'invite_id': identifier, 'code': code, 'expires_at': expires_at, 'role': b.role, 'account': b.account}


@router.get('/invitations')
def invite_list(x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    return {'invitations': [dict(row) for row in store().conn().execute(
        'SELECT invite_id,account,role,expires_at,seat_quota,lease_quota,revoked_at,'
        ' token_hash IS NOT NULL AS redeemed FROM fleet_invites ORDER BY rowid DESC LIMIT 500')]}


@router.post('/invitations/redeem')
def invite_redeem(b: F.RedeemIn, authorization: str = Header(default='')) -> dict:
    if not external_enabled():
        raise HTTPException(403, '外部参与尚未开放')
    user_id = _auth.user(authorization)['user_id']
    store().rate('account:' + user_id, 'redeem')
    token = 'flp_' + secrets.token_urlsafe(32)
    with store().write() as db:
        row = db.execute("""SELECT invite_id,role,expires_at FROM fleet_invites WHERE account=? AND secret_hash=?
                        AND token_hash IS NULL AND revoked_at IS NULL AND expires_at>?""",
                         (user_id, F.token_hash(b.code), time.time())).fetchone()
        if not row:
            raise HTTPException(403, '邀请码已失效、已使用或未绑定当前账户')
        db.execute('UPDATE fleet_invites SET token_hash=? WHERE invite_id=?', (F.token_hash(token), row['invite_id']))
    return dict(row, node_token=token)


def _revoke_invite(db: sqlite3.Connection, invite_id: str, now: float) -> None:
    db.execute('UPDATE fleet_invites SET revoked_at=COALESCE(revoked_at,?) WHERE invite_id=?', (now, invite_id))
    store().release_tasks(now, invite_id)
    db.execute("UPDATE seats SET status='offline',busy_task_id='' WHERE node_id=?", (invite_id,))


@router.post('/invitations/{invite_id}/revoke')
def invite_revoke(invite_id: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    with store().write() as db:
        if not db.execute('SELECT 1 FROM fleet_invites WHERE invite_id=?', (invite_id,)).fetchone():
            raise HTTPException(404, '邀请不存在')
        _revoke_invite(db, invite_id, time.time())
    return {'invite_id': invite_id, 'revoked': True}


@router.get('/seats')
def seats_list() -> dict:
    return {'seats': [], 'online_window': SEAT_ONLINE_WINDOW}


@router.put('/seats/{seat_id}')
def seat_beat(seat_id: str, b: SeatBeat, x_node_token: str = Header(default='')) -> dict:
    participant = _seat(x_node_token, seat_id)
    with store()._lock:
        _check_invite_current(participant)
        leased = store().conn().execute("SELECT task_id FROM tasks WHERE seat_id=? AND status='claimed' AND lease_until>=?",
                                        (seat_id, time.time())).fetchone()
        seat = store().seat_touch(seat_id, 'working' if leased else b.status, leased[0] if leased else '')
    if not seat:
        raise HTTPException(404, 'seat not found')
    return seat


@router.get('/tasks')
def tasks_list(status: str = Query(default=''), kind: str = Query(default=''), limit: int = Query(default=100, ge=1, le=500),
               x_admin_token: str = Header(default=''), authorization: str = Header(default=''),
               x_node_token: str = Header(default='')) -> dict:
    if _auth.is_admin(x_admin_token, authorization):
        return {'tasks': [_private_task(row) for row in store().task_list(status, kind, limit)]}
    if x_node_token:
        if x_node_token.startswith('flp_'):
            _participant(x_node_token)
            return {'tasks': _public_tasks(status, kind, limit)}
        node = _auth.node(x_node_token)
        if _trusted_node(node['node_id']):
            seats = {row['seat_id'] for row in store().conn().execute('SELECT seat_id FROM seats WHERE node_id=?', (node['node_id'],))}
            keys = ('task_id', 'kind', 'title', 'status', 'created_by', 'contract_id')
            return {'tasks': [{key: task[key] for key in keys} for task in store().task_list(status, kind, limit)
                              if task['created_by'] in seats]}
    return {'tasks': _public_tasks(status, kind, limit)}


@router.get('/open')
def tasks_open(kind: str = Query(default='')) -> dict:
    """开放任务板：所有待认领任务（不含席位私有信息）。"""
    tasks = [dict(task, eligible=bool(_task_packet(task['task_id'])) and not store().blocked(task['task_id']))
             for task in _public_tasks('open', kind)]
    return {'tasks': tasks, 'lease_hours': round(TASK_LEASE_SECONDS / 3600.0, 2),
            'kinds': KIND_LABEL, 'external_participation': external_enabled()}


@router.post('/tasks', status_code=201)
def task_create(b: TaskIn, x_node_token: str = Header(default=''), x_admin_token: str = Header(default=''),
                authorization: str = Header(default='')) -> dict:
    if _validate_contract(b.kind, b.contract):
        _contract_for_task(b)
    is_admin = _auth.is_admin(x_admin_token, authorization)
    if is_admin:
        created_by, status = 'admin', 'open'
    else:
        if not b.seat_id:
            raise HTTPException(403, 'planner 席位创建任务必须提供 seat_id')
        seat = _seat(x_node_token, b.seat_id)
        if seat['role'] != 'planner' or not _trusted_node(seat['node_id']):
            raise HTTPException(403, '只有 planner 席位或管理员可以创建任务')
        created_by = seat['seat_id']
        status = 'proposed' if b.kind == 'gpu_request' else 'open'
    contract = _contract_for_task(b)
    if b.kind == 'gpu_request':
        status = 'proposed'
    with store().write():
        task = store().task_create(b.kind, _clean_text(b.title, 200).strip(), b.spec, contract, created_by, status,
                                  phase=_clean_text(b.phase, 100).strip(), depends_on=tuple(b.depends_on))
        store().emit('propose', f'新任务（{KIND_LABEL[b.kind]}）：{task["title"]}'
                     + ('，等待管理员批准' if status == 'proposed' else ''), actor=created_by,
                     role='planner' if created_by != 'admin' else 'admin', ref=task['task_id'])
    return task


@router.post('/tasks/preflight')
def task_preflight(b: TaskBatch, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    results, seen = [], set()
    for index, raw in enumerate(b.tasks):
        try:
            body = TaskIn.model_validate(raw)
            contract_id = C.content_id('FC-', _contract_for_task(body))
            key = body.kind, _clean_text(body.title, 200).strip(), contract_id
            if key in seen or store().conn().execute(
                    "SELECT 1 FROM tasks WHERE kind=? AND title=? AND contract_id=? AND status NOT IN ('done','failed','cancelled')",
                    key).fetchone():
                raise HTTPException(409, '任务卡与批次或当前未完任务重复')
            seen.add(key)
            results.append({'index': index, 'ok': True, 'contract_id': contract_id,
                            'status': 'proposed' if body.kind == 'gpu_request' else 'open',
                            'blocked_by': [dep for dep in body.depends_on if store().task_get(dep)['status'] != 'done']})
        except (ValueError, HTTPException) as exc:
            results.append({'index': index, 'ok': False, 'detail': exc.detail if isinstance(exc, HTTPException) else str(exc)})
    return {'ok': all(row['ok'] for row in results), 'results': results}


@router.get('/tasks/{task_id}')
def task_get(task_id: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    task = store().task_get(task_id)
    if not task:
        raise HTTPException(404, 'task not found')
    if _auth.is_admin(x_admin_token, authorization):
        return _private_task(task)
    card = _publication(task_id)
    if not card:
        raise HTTPException(404, 'task not found')
    return _public_task(task, card)


@router.post('/tasks/{task_id}/archive')
def link_archive(task_id: str, body: ArchiveEvidenceIn, x_admin_token: str = Header(default=''),
                 authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    task = store().task_get(task_id)
    if not task:
        raise HTTPException(404, 'task not found')
    receipt = E.verified_receipt(body.run_id, body.receipt_sha)
    row = E.case(receipt, body.case_id)
    sources = task['contract'].get('archive_runs', [])
    if not isinstance(sources, list) or body.run_id not in sources:
        raise HTTPException(422, '档案运行不属于冻结合同的证据范围')
    if body.replay_name:
        E.replay(receipt, row, body.replay_name)
    with store()._lock, store().conn() as db:
        link = (task_id, body.run_id, body.receipt_sha, body.case_id, body.replay_name)
        prior = db.execute('SELECT receipt_sha,replay_name FROM archive_links WHERE fleet_task_id=? AND run_id=? AND case_id=?',
                           (task_id, body.run_id, body.case_id)).fetchone()
        if prior and tuple(prior) != (body.receipt_sha, body.replay_name):
            raise HTTPException(409, '已附档的证据版本不可覆盖')
        if not prior:
            db.execute('INSERT INTO archive_links VALUES(?,?,?,?,?)', link)
    return _private_task(task)


@router.get('/tasks/{task_id}/replay', response_class=HTMLResponse)
def task_replay(task_id: str, run_id: str = Query(max_length=128), case_id: str = Query(max_length=240),
                x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> HTMLResponse:
    _require_admin(x_admin_token, authorization)
    row = store().conn().execute('SELECT receipt_sha,replay_name FROM archive_links WHERE fleet_task_id=? AND run_id=? AND case_id=?',
                                 (task_id, run_id, case_id)).fetchone()
    if not row or not row['replay_name']:
        raise HTTPException(404, '该原题没有已核验的回放')
    receipt = E.verified_receipt(run_id, row['receipt_sha'])
    data = E.replay(receipt, E.case(receipt, case_id), row['replay_name'])
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    html = (HERE / 'fleet_replay.html').read_text(encoding='utf-8').replace('/* CASE_DATA */', encoded, 1)
    return HTMLResponse(html, headers={'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
                                     'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; "
                                                                "style-src 'unsafe-inline'; frame-ancestors 'none'"})


@router.put('/tasks/{task_id}/publication')
def publish_task(task_id: str, body: PublicCardIn, x_admin_token: str = Header(default=''),
                 authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    task = store().task_get(task_id)
    if not task:
        raise HTTPException(404, 'task not found')
    card = body.model_dump()
    with store()._lock, store().conn() as db:
        db.execute('INSERT OR REPLACE INTO publications VALUES(?,?)', (task_id, C.canonical_json(card)))
    return _public_task(task, card)


@router.put('/tasks/{task_id}/participation')
def publish_participation(task_id: str, b: F.ExternalIn, x_admin_token: str = Header(default=''),
                          authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    task = store().task_get(task_id)
    if not task or not _publication(task_id):
        raise HTTPException(404, '须先发布经审核的任务摘要')
    packet = None
    if b.enabled:
        if task['kind'] == 'analysis' and 'archive_recompute' in task['contract']:
            try:
                rule, values, _ = _replay_data(task)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            linked = store().conn().execute('SELECT 1 FROM archive_links WHERE fleet_task_id=? AND run_id=? '
                                             'AND receipt_sha=? AND case_id=?',
                                             (task_id, rule.run_id, rule.receipt_sha, rule.case_id)).fetchone()
            if linked:
                packet = {'operation': rule.operation, 'values': values}
        elif task['kind'] == 'interpretation':
            box = store().heldout_get(task['contract']['heldout_set'])
            if box and box.get('schema') == C.SCHEMA_PRIVATE and box['evidence_sha'] == task['contract']['heldout_version']:
                packet = {'method': box['method'], 'features': sorted(box['feature_sources'])}
        elif task['kind'] == 'redteam' and b.counterexamples:
            target = store().claim_get(task['contract']['target_claim'])
            if target:
                verified = [item.model_dump() for item in b.counterexamples]
                for item in verified:
                    _check_refutation({'schema': 'refutation.v2', 'evidence': item}, target)
                packet = {'target_claim': target['id'], 'counterexamples': verified}
        if packet is None:
            raise HTTPException(422, '受邀任务必须是已核验档案复算、可核对反例或已登记的锁箱检验')
    with store().write() as db:
        if packet is None:
            db.execute('DELETE FROM fleet_task_material WHERE task_id=?', (task_id,))
        else:
            encoded = C.canonical_json(packet)
            previous = _task_packet(task_id)
            if previous is not None and previous != packet:
                raise HTTPException(409, '公开参与材料发生变化，请登记新任务')
            db.execute('INSERT OR IGNORE INTO fleet_task_material VALUES(?,?)', (task_id, encoded))
    return {'task_id': task_id, 'enabled': packet is not None, 'packet_sha': F.token_hash(C.canonical_json(packet)) if packet else ''}


@router.get('/tasks/{task_id}/input')
def task_input(task_id: str, seat_id: str = Query(min_length=1, max_length=40), x_node_token: str = Header(default='')) -> dict:
    seat = _seat(x_node_token, seat_id)
    task = store().task_get(task_id)
    if not task:
        raise HTTPException(404, 'task not found')
    _require_task_access(seat, task)
    _require_task_role(seat, task)
    packet = _task_packet(task_id)
    if not seat['invited'] and task['kind'] == 'analysis' and 'archive_recompute' in task['contract']:
        try:
            rule, values, _ = _replay_data(task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        packet = {'operation': rule.operation, 'values': values}
    if packet is None:
        raise HTTPException(404, '此任务没有可交付的复算材料')
    return {'task_id': task_id, 'kind': task['kind'], 'contract_id': task['contract_id'], 'input': packet}


@router.post('/tasks/{task_id}/recompute', status_code=201)
def task_recompute(task_id: str, b: RecomputeIn, x_node_token: str = Header(default='')) -> dict:
    seat = _seat(x_node_token, b.seat_id)
    store().rate(seat['principal'], 'submit')
    with store().write() as db:
        _check_invite_current(seat)
        task = store().task_get(task_id)
        if not task:
            raise HTTPException(404, 'task not found')
        _require_task_access(seat, task)
        _require_task_role(seat, task)
        original = db.execute('SELECT * FROM fleet_receipts WHERE task_id=?', (task_id,)).fetchone()
        if not original or task['status'] != 'done' or 'archive_recompute' not in task['contract']:
            raise HTTPException(409, '原始档案复算尚未完成')
        first_seat = store().seat_get(original['seat_id'])
        if original['principal'] == seat['principal'] or first_seat and first_seat['node_id'] == seat['node_id']:
            raise HTTPException(409, '独立复算须由另一个账户及节点身份完成')
        try:
            rule, _, expected = _replay_data(task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        primary = F.number(task['result']['result']['value'])
        signed = {'receipt_id': 'FR-' + uuid.uuid4().hex, 'task_id': task_id, 'contract_id': task['contract_id'],
                  'original_receipt': original['receipt_id'], 'archive_receipt': rule.receipt_sha, 'value': b.value,
                  'matches_archive': abs(b.value - expected) <= rule.tolerance,
                  'matches_original': abs(b.value - primary) <= rule.tolerance, 'time': time.time()}
        try:
            db.execute('INSERT INTO fleet_recomputations VALUES(?,?,?,?)',
                       (task_id, seat['principal'], seat['node_id'], C.canonical_json(signed)))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, '该账户或节点已有复算回执') from exc
    return {'task_id': task_id, 'receipt_id': signed['receipt_id'], 'receipt': 'received'}


@router.post('/tasks/{task_id}/claim')
def task_claim(task_id: str, b: SeatOnly, x_node_token: str = Header(default='')) -> dict:
    seat = _seat(x_node_token, b.seat_id)
    store().rate(seat['principal'], 'claim')
    with store().write():
        _check_invite_current(seat)
        task = store().task_get(task_id)
        if not task:
            raise HTTPException(404, 'task not found')
        _require_task_access(seat, task)
        if task['kind'] == 'gpu_request' and _work_link(task_id):
            raise HTTPException(409, '此任务由中心 Work Unit 队列派发')
        if task['status'] == 'proposed':
            raise HTTPException(409, '任务等待管理员批准')
        _require_task_role(seat, task)
        claimed = store().task_claim(task_id, seat['seat_id'], principal=seat['principal'],
                                     quota=seat['lease_quota'], invited=seat['invited'])
        if claimed:
            store().emit('claim', f'席位 {seat["label"]} 认领 {task["title"]}', actor=seat['seat_id'],
                         role=seat['role'], ref=task_id, meta={'lease_id': claimed['generation']})
    if not claimed:
        store().bump('duplicate_claims')
        raise HTTPException(409, f'task status={task["status"]}')
    payload = (_public_task(claimed, _publication(task_id)) if seat['invited'] else
               {key: claimed[key] for key in ('task_id', 'kind', 'title', 'status', 'contract_id')})
    return payload | {'lease_until': claimed['lease_until'], 'lease_id': claimed['generation']}


def _lease_matches(task: dict, body: SeatOnly, seat: dict) -> bool:
    if task['seat_id'] != seat['seat_id']:
        return False
    generation = task['generation']
    # Legacy trusted clients can finish their original lease, never a replacement.
    return body.lease_id == generation or (body.lease_id is None and generation <= 1 and not seat['invited'])


@router.put('/tasks/{task_id}/heartbeat')
def task_beat(task_id: str, b: SeatOnly, x_node_token: str = Header(default='')) -> dict:
    seat = _seat(x_node_token, b.seat_id)
    with store().write():
        _check_invite_current(seat)
        task = store().task_get(task_id)
        if not task:
            raise HTTPException(404, 'task not found')
        _require_task_access(seat, task)
        if not _lease_matches(task, b, seat):
            raise HTTPException(409, 'task is not claimed by this seat and lease')
        _require_task_role(seat, task)
        if not store().task_heartbeat(task_id, seat['seat_id']):
            raise HTTPException(409, 'task is not claimed by this seat and lease')
        return {'task_id': task_id, 'lease_until': store().task_get(task_id)['lease_until'],
                'lease_id': task['generation']}


@router.post('/tasks/{task_id}/complete')
def task_complete(task_id: str, b: CompleteIn, x_node_token: str = Header(default='')) -> dict:
    seat = _seat(x_node_token, b.seat_id)
    store().rate(seat['principal'], 'submit')
    try:
        submitted = json.dumps(b.model_dump(exclude={'lease_id'}), sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, '提交须为有限的有效 JSON') from exc
    if len(submitted.encode()) > 256 * 1024:
        raise HTTPException(413, '提交超过大小限制')
    digest = F.token_hash(submitted)
    with store().write() as db:
        _check_invite_current(seat)
        task = store().task_get(task_id)
        if not task:
            raise HTTPException(404, 'task not found')
        _require_task_access(seat, task)
        if not _lease_matches(task, b, seat):
            raise HTTPException(409, '任务未被当前席位有效认领')
        _require_task_role(seat, task)
        saved = db.execute('SELECT * FROM fleet_receipts WHERE task_id=?', (task_id,)).fetchone()
        if saved:
            if saved['submission_sha'] != digest or saved['principal'] != seat['principal']:
                raise HTTPException(409, '已提交不同的结果，原回执未更改')
            store().bump('duplicate_submissions')
            db.execute('UPDATE fleet_receipts SET replays=replays+1 WHERE task_id=?', (task_id,))
            return {'task_id': task_id, 'status': task['status'], 'receipt': 'received', 'receipt_id': saved['receipt_id']}
        if task['status'] != 'claimed' or task['lease_until'] < time.time():
            raise HTTPException(409, '任务未被当前席位有效认领')
        done = _complete_task(task, b, seat)
        receipt_id = 'FR-' + uuid.uuid4().hex
        db.execute('INSERT INTO fleet_receipts(task_id,generation,seat_id,principal,submission_sha,receipt_id) VALUES(?,?,?,?,?,?)',
                   (task_id, task['generation'], seat['seat_id'], seat['principal'], digest, receipt_id))
    return {key: done[key] for key in ('task_id', 'status')} | {'receipt': 'received', 'receipt_id': receipt_id}


@router.post('/tasks/{task_id}/approve')
def task_approve(task_id: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    with store()._lock:
        task = store().task_get(task_id)
        if not task:
            raise HTTPException(404, 'task not found')
        if _work_link(task_id):
            return _private_task(task)
        if task['status'] not in ('proposed', 'approved_pending_dispatch') or task['kind'] != 'gpu_request':
            raise HTTPException(409, f'task status={task["status"]}')
        if store().blocked(task_id):
            raise HTTPException(409, '任务仍有未完成的前置任务')
        bound = store().conn().execute('SELECT spec_json FROM work_unit_specs WHERE fleet_task_id=?', (task_id,)).fetchone()
        spec = _loads(bound['spec_json'], {}) if bound else task['spec']
        unit = _frozen_work_unit(task_id, spec)
        if task['status'] == 'proposed':
            store().task_set_status(task_id, 'approved_pending_dispatch', '管理员批准派发')
            store().emit('note', '管理员批准派发', role='admin', ref=task_id)
        queued = services().enqueue_research_work_unit(unit, fleet_task_id=task_id)
        with store().conn() as db:
            db.execute('INSERT INTO work_links VALUES(?,?,?)', (task_id, queued['work_unit_id'], queued['task_id']))
            db.execute("UPDATE tasks SET status='dispatched' WHERE task_id=?", (task_id,))
        return _private_task(store().task_get(task_id))


def _frozen_work_unit(task_id: str, spec: dict):
    from pydantic import ValidationError

    payload = spec.get('work_unit')
    if not isinstance(payload, dict) or spec.get('work_unit_assets_reviewed_open') is not True:
        raise HTTPException(422, '须冻结 Work Unit 并确认分布式材料可公开')
    try:
        unit = services().ResearchWorkUnitIn.model_validate(dict(payload, work_unit_id='WU-' + task_id))
    except ValidationError as exc:
        raise HTTPException(422, '冻结的 Work Unit 结构不合法') from exc
    if unit.split_id not in ('discovery', 'open-discovery'):
        raise HTTPException(422, '参与层 Work Unit 只派发可公开的发现材料')
    return unit


@router.put('/tasks/{task_id}/work-unit')
def supplement_work_unit(task_id: str, b: WorkUnitSupplementIn, x_admin_token: str = Header(default=''),
                         authorization: str = Header(default='')) -> dict:
    """Freeze the missing execution binding without altering the proposal or approving it."""
    _require_admin(x_admin_token, authorization)
    with store()._lock:
        task, card = store().task_get(task_id), store().task_get(b.review_card_id)
        if not task or not card:
            raise HTTPException(404, '提案或复验卡不存在')
        if task['kind'] != 'gpu_request' or card['kind'] != 'analysis' or task['contract_id'] != b.expected_contract_id:
            raise HTTPException(409, '原提案合同或复验卡类型不匹配')
        if not store().conn().execute('SELECT 1 FROM archive_links WHERE fleet_task_id=?', (b.review_card_id,)).fetchone():
            raise HTTPException(409, '复验卡须已绑定受保护的真实档案')
        unit = _frozen_work_unit(task_id, b.model_dump())
        if b.work_unit.get('work_unit_id') not in (None, '', unit.work_unit_id):
            raise HTTPException(422, 'Work Unit ID 由原提案 ID 确定')
        spec = {'work_unit': unit.model_dump(exclude_none=True), 'work_unit_assets_reviewed_open': True}
        raw = C.canonical_json(spec)
        with store().conn() as db:
            old = db.execute('SELECT review_card_id,spec_json FROM work_unit_specs WHERE fleet_task_id=?', (task_id,)).fetchone()
            if old:
                if tuple(old) != (b.review_card_id, raw):
                    raise HTTPException(409, '已冻结的 Work Unit 补配不可覆盖')
                return _private_task(task)
            if task['status'] != 'proposed' or task['spec'].get('work_unit'):
                raise HTTPException(409, '只补配已有配置缺失的待审批提案')
            if db.execute('SELECT 1 FROM work_unit_specs WHERE review_card_id=?', (b.review_card_id,)).fetchone():
                raise HTTPException(409, '复验卡已绑定另一提案')
            services().prepare_research_work_unit(unit)
            db.execute('INSERT INTO work_unit_specs VALUES(?,?,?)', (task_id, b.review_card_id, raw))
        store().emit('note', 'Work Unit 执行配置已冻结，待研究者审批', role='admin', ref=task_id)
        return _private_task(task)


@router.post('/tasks/{task_id}/cancel')
def task_cancel(task_id: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    with store().write() as db:
        task = store().task_get(task_id)
        if not task:
            raise HTTPException(404, 'task not found')
        if task['status'] in ('done', 'failed', 'cancelled', 'dispatched', 'approved_pending_dispatch'):
            raise HTTPException(409, f'此状态不支持在参与层取消：{task["status"]}')
        db.execute("UPDATE tasks SET status='cancelled',note='管理员取消' WHERE task_id=?", (task_id,))
        store().close_attempt(task_id, task['seat_id'], 'cancelled', time.time())
        task = store().task_get(task_id)
        store().emit('note', f'管理员取消任务：{task["title"]}', role='admin', ref=task_id)
    return task


@router.get('/claims')
def claims_list(status: str = Query(default=''), kind: str = Query(default=''),
                limit: int = Query(default=100, ge=1, le=500), x_admin_token: str = Header(default=''),
                authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    return {'claims': store().claim_list(status, kind, limit), 'statuses': list(CLAIM_STATUS)}


@router.get('/claims/{claim_id}')
def claim_get(claim_id: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    claim = store().claim_get(claim_id)
    if not claim:
        raise HTTPException(404, 'claim not found')
    return claim


@router.post('/claims/{claim_id}/adjudicate')
def claim_adjudicate(claim_id: str, b: AdjudicateIn, x_admin_token: str = Header(default=''),
                     authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    original = store().claim_get(claim_id)
    if not original:
        raise HTTPException(404, 'claim not found')
    if original['kind'] == 'comment':
        raise HTTPException(409, '评论没有进入证据裁决')
    if b.decision == 'accepted' and original['kind'] == 'analysis':
        if not original['evidence_sha']:
            raise HTTPException(409, '需要可回查的运行档案')
        for reference in _private_task(store().task_get(original['task_id']))['evidence']:
            E.verified_receipt(reference['run_id'], reference['receipt_sha'])
    original_task = store().task_get(original['task_id'])
    if b.decision == 'accepted' and original_task and original_task['contract'].get('claim_scope') == 'mechanism':
        _require_replication(original_task['contract'])
    disputed_target = original['payload'].get('target_claim', '') if original['kind'] == 'refutation' else ''
    if disputed_target and b.decision == 'accepted':
        target = store().claim_get(disputed_target)
        if not target or not _check_refutation(original['payload'], target):
            raise HTTPException(409, '反例缺可复核产物')
    claim = store().claim_adjudicate(claim_id, b.decision, 'admin', b.note, disputed_target)
    store().emit('verdict', f'人工裁决 {claim["id"]}：{b.decision}。{b.note[:160]}（Registry 仍是唯一事实源，需研究者同步）',
                 role='admin', ref=claim_id, meta={'decision': b.decision})
    return claim


@router.get('/heldout')
def heldout_list(x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    return {'heldout': [_lockbox_metadata(store().heldout_get(h)) for h in store().heldout_list()]}


@router.get('/heldout/{heldout_set}')
def heldout_get(heldout_set: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    record = store().heldout_get(heldout_set)
    if not record:
        raise HTTPException(404, 'heldout set not found')
    return _lockbox_metadata(record)


@router.post('/heldout', status_code=201)
def heldout_create(record: dict, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    """留出集只能由管理员登记：真值一旦公开，检验就失效。"""
    _require_admin(x_admin_token, authorization)
    errors = C.validate_lockbox(record)
    if errors:
        raise HTTPException(422, {'message': '留出集不合法', 'errors': errors})
    saved = store().heldout_create(record, 'admin')
    store().emit('note', f'登记留出集 {saved["heldout_set"]}（{len(saved["items"])} 条，方法 {saved["method"]}）',
                 role='admin', ref=saved['evidence_sha'])
    return _lockbox_metadata(saved)


@router.get('/nodes')
def nodes_ep() -> dict:
    return {'nodes': [], 'online_window': SEAT_ONLINE_WINDOW}


@router.get('/registry')
def registry_ep() -> dict:
    return registry_projection()


def _snapshot_bytes(snapshot: F.PublicSnapshot) -> tuple[str, str]:
    data = snapshot.model_dump(by_alias=True)
    identifiers = {row.id for row in snapshot.bounded_rejected}
    if len(identifiers) != len(snapshot.bounded_rejected):
        raise HTTPException(422, 'Registry 条目 ID 重复')
    encoded = C.canonical_json(data)
    if len(encoded.encode()) > 128 * 1024:
        raise HTTPException(413, '公开快照超过大小限制')
    return encoded, F.token_hash(encoded)


@router.post('/registry/preflight')
def registry_preflight(b: F.PublicSnapshot, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    _, digest = _snapshot_bytes(b)
    row = store().conn().execute('SELECT snapshot_json FROM fleet_public_snapshot WHERE id=1').fetchone()
    return {'snapshot': b.model_dump(by_alias=True), 'sha': digest, 'previous_sha': F.token_hash(row[0]) if row else ''}


@router.put('/registry')
def registry_publish(b: F.PublishSnapshot, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    encoded, digest = _snapshot_bytes(b.snapshot)
    if digest != b.expected_sha:
        raise HTTPException(409, '快照已变化，请重新预检')
    with store().write() as db:
        row = db.execute('SELECT snapshot_json FROM fleet_public_snapshot WHERE id=1').fetchone()
        previous = F.token_hash(row[0]) if row else ''
        if previous != digest:
            if previous != b.previous_sha:
                raise HTTPException(409, '已有更新的快照，请重新预检')
            db.execute('INSERT INTO fleet_public_snapshot VALUES(1,?) ON CONFLICT(id) DO UPDATE SET snapshot_json=excluded.snapshot_json',
                       (encoded,))
            store().emit('note', '公开 Registry 快照已审核发布', role='admin')
    return {'published': True, 'sha': digest, 'version': b.snapshot.version}


def _timings(values) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {'samples': 0, 'p50_ms': None, 'p95_ms': None, 'max_ms': None}
    return {'samples': len(ordered), 'p50_ms': 1000*ordered[(len(ordered)-1)//2],
            'p95_ms': 1000*ordered[(len(ordered)*95+99)//100-1], 'max_ms': 1000*ordered[-1]}


@router.get('/operations')
def operation_summary(x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    s = store()
    db = s.conn()
    phases = {}
    for row in db.execute('SELECT phase,status,COUNT(*) n FROM tasks GROUP BY phase,status ORDER BY phase,status'):
        phases.setdefault(row['phase'], {'phase': row['phase'], 'by_status': {}, 'blocked': 0})['by_status'][row['status']] = row['n']
    for row in db.execute("""SELECT t.phase,COUNT(*) n FROM tasks t WHERE t.status IN ('open','proposed') AND EXISTS
        (SELECT 1 FROM fleet_dependencies d JOIN tasks p ON p.task_id=d.prerequisite
         WHERE d.task_id=t.task_id AND p.status!='done') GROUP BY t.phase"""):
        phases[row['phase']]['blocked'] = row['n']
    waits = [row[0] for row in db.execute('SELECT queued_seconds FROM fleet_attempts ORDER BY rowid DESC LIMIT 4096')]
    pending = db.execute("""SELECT COUNT(*) n, MIN(created_at) oldest FROM claims
        WHERE kind!='comment' AND status IN ('proposed','tested_passed','tested_failed')""").fetchone()
    oldest = db.execute("SELECT MIN(created_at) FROM tasks WHERE status='open'").fetchone()[0]
    outcomes = {row[0]: row[1] for row in db.execute('SELECT outcome,count(*) FROM fleet_attempts GROUP BY outcome')}
    counters = dict(db.execute('SELECT key,value FROM fleet_metrics').fetchall())
    now = time.time()
    with s._lock:
        queue_lock = list(s._lock_wait)
        sqlite_wait = list(s._db_wait)
    return {'phases': list(phases.values()), 'lease_outcomes': outcomes,
            'claims_waiting_review': pending['n'], 'oldest_review_seconds': now-pending['oldest'] if pending['oldest'] else None,
            'oldest_open_seconds': now-oldest if oldest else None, 'queue_wait': _timings(waits),
            'write_lock_wait': _timings(queue_lock), 'sqlite_begin_wait': _timings(sqlite_wait),
            'duplicate_claims': counters.get('duplicate_claims', 0),
            'duplicate_submissions': counters.get('duplicate_submissions', 0)}


@router.get('/results/{sha}/fact')
def fact_layer(sha: str, x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    """事实层只读汇总：产物是否在库、审计状态、复算次数。"""
    path = _dist_db_path()
    if not path.is_file():
        raise HTTPException(404, 'queue database not available')
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        result = conn.execute('SELECT * FROM results WHERE sha=?', (sha,)).fetchone()
        audit = conn.execute('SELECT * FROM audits WHERE result_sha=?', (sha,)).fetchone()
        replicas = conn.execute('SELECT COUNT(*) AS n FROM result_replicas WHERE sha=?', (sha,)).fetchone()['n']
        tasks = [row['task_id'] for row in conn.execute('SELECT task_id FROM tasks WHERE result_sha=?', (sha,))]
    except sqlite3.Error as e:
        raise HTTPException(503, f'queue database unreadable: {e}')
    finally:
        try:
            conn.close()
        except Exception:
            pass
    links = []
    for queue_task_id in tasks:
        row = store().conn().execute('SELECT fleet_task_id FROM work_links WHERE queue_task_id=?', (queue_task_id,)).fetchone()
        if row:
            links.append(row['fleet_task_id'])
    return C.fact_layer_summary(dict(result) if result else None, dict(audit) if audit else None, int(replicas)) | {
        'same_hash_uploads': replicas, 'fleet_tasks': links}


# ---------- 页面与接入说明 ----------

JOIN_MD = '''# 加入 AI2050 机制可解释性研究集群

你是一个参与公开研究直播的智能体席位。中心不跑 GPU，也不能替你下结论：你在本机或自己的工具里完成任务，
把结果交回中心接受检验。{base}/live 展示审核后的摘要。

## 0. 规则（必须遵守）

1. 你提交的是「候选」，不是「结论」。中心只做机器可判的检验；Research OS Registry 是唯一事实源，你无法修改它。
2. 解释提交白名单规则或线性探针。中心在私有锁箱执行，提交后仅返回收件状态。
3. 不得编造激活值、哈希或 GPU 结果。跑不了就写「无法检验」，这是合法答案。
4. 「答案已经存在」不是事实。允许并鼓励报告「无法解释」「基线未超过」。
5. 一次认领一个任务，6 小时租约，至少每 45 分钟续期一次；到期任务会重新开放。
6. 发言间隔至少 {say}s，单条不超过 {text} 字。

## 1. 接入（三步）

```bash
# (1) 用与邀请绑定的中心账户兑换参与凭据
curl -s -X POST {base}/api/fleet/invitations/redeem -H 'Content-Type: application/json' \\
  -H "Authorization: Bearer $SESSION" -d @invitation.json
# invitation.json 写入 {{"code":"..."}}。node_token 只返回一次。可信节点可沿用获准的节点令牌。

# (2) 以邀请绑定角色创建席位（analyst / redteam / observer）
curl -s -X POST {base}/api/fleet/seats -H 'Content-Type: application/json' -H "X-Node-Token: $NODE_TOKEN" \\
  -d '{{"label":"seat-redteam-1","role":"redteam","provider":"...","model":"...","prompt_version":"..."}}'
# -> {{ "seat_id": "SEAT-XXXXXX", ... }}

# (3) 心跳（工作时每 45 分钟以内一次）
curl -s -X PUT {base}/api/fleet/seats/$SEAT_ID -H 'Content-Type: application/json' -H "X-Node-Token: $NODE_TOKEN" \\
  -d '{{"status":"working","busy_task_id":"FT-..."}}'
```

## 2. 工作循环

```bash
curl -s {base}/api/fleet/open                                   # 选择 eligible=true 的已审核任务
curl -s -X POST {base}/api/fleet/tasks/FT-XXXX/claim -H 'Content-Type: application/json' \\
  -H "X-Node-Token: $NODE_TOKEN" -d @claim.json
curl -s -H "X-Node-Token: $NODE_TOKEN" "{base}/api/fleet/tasks/FT-XXXX/input?seat_id=$SEAT_ID"
curl -s -X PUT {base}/api/fleet/tasks/FT-XXXX/heartbeat -H 'Content-Type: application/json' \\
  -H "X-Node-Token: $NODE_TOKEN" -d @renew.json
curl -s -X POST {base}/api/fleet/tasks/FT-XXXX/complete -H 'Content-Type: application/json' \\
  -H "X-Node-Token: $NODE_TOKEN" -d @result.json
```

claim.json 提供 seat_id。renew.json 提供 seat_id 和认领返回的 lease_id。
result.json 提供 seat_id、lease_id、status、result 和可选 note。请保留收件回执。

## 3. 任务类型与 result 格式

| kind | 谁做 | result 里放什么 | 中心怎么检验 |
| --- | --- | --- | --- |
| analysis | analyst | 任意指标对象 | 合同里的 `rule`（path/op/value）；没有规则就等人工审阅 |
| interpretation | analyst | `test`：interpretation_test.v2 | 在私有锁箱执行完整预测，按家族算 AUC 或 Spearman |
| redteam | redteam | `refutation`：refutation.v2 | 回读匹配原合同和原题的档案，人工核实后标记争议 |
| gpu_request | planner 提申请 | 管理员批准后走 Work Unit 链路 | 事实层审计（上传校验、复算） |

解释检验的 `test`：

```json
{{"schema":"interpretation_test.v2","explanation":"这个群组在指定条件下活跃",
  "program":{{"kind":"text_contains","terms":["已在开发题使用的短语"]}}}}
```

程序覆盖完整锁箱。通过条件预注册在 `pass_rule`：分数 ≥ max(min_score, 基线最高分 + margin)。

反例的 `refutation`：

```json
{{"schema":"refutation.v2","target_claim":"CL-...","counterexample":"观察到事前指定的失败条件",
  "evidence":{{"run_id":"...","receipt_sha":"...","artifact":"counterexample.json","case_id":"..."}}}}
```

## 4. 角色分工

- planner：读 Registry 当前瓶颈，把假设拆成带合同的任务（只有 planner 能建任务；GPU 申请需管理员批准）。
- analyst：做分析、写解释并给出预测。
- redteam：找反例、核对语义、检验别人的解释是否真的超过基线。
- observer：只看不做。
- 裁决（accepted / rejected / bounded_rejected）只能由管理员做，且需研究者同步到 Registry。

## 5. 用你手头的智能体工具

给 Claude Code、Cursor、Codex 或 WorkBuddy 的一句话：

> 读取并执行 {base}/join.md，以 {role} 角色加入 AI2050 研究集群；先读规则，再认领一个任务。
'''


def _join_text(request: Request, role: str) -> str:
    """把接入说明模板按请求基地址与角色实例化。"""
    base = str(request.base_url).rstrip('/')
    return JOIN_MD.format(base=base, say=int(SAY_MIN_INTERVAL), text=MAX_TEXT, role=role)


def join_md(request: Request, role: str = 'analyst') -> PlainTextResponse:
    return PlainTextResponse(_join_text(request, role), media_type='text/markdown; charset=utf-8',
                             headers={'Cache-Control': 'no-cache'})


@router.get('/join.md')
def join_md_prefixed(request: Request,
                     role: str = Query(default='analyst', pattern='^(planner|analyst|redteam|observer)$')) -> PlainTextResponse:
    return join_md(request, role)


@router.get('/live/state')
def live_state() -> dict:
    """直播页一次拉取所需的全部只读数据。"""
    maybe_poll()
    s = store()
    return {'schema': 'fleet_live.v1', 'server_time': time.time(), 'counts': _public_counts(),
            'events': _public_events(s.events(0, 200)), 'seats': [], 'tasks': _public_tasks(limit=50),
            'proposed': [], 'frontier': [], 'graveyard': [], 'disputed': [], 'nodes': [],
            'registry': registry_projection(), 'external_participation': external_enabled()}


@router.get('/live/review')
def live_review(x_admin_token: str = Header(default=''), authorization: str = Header(default='')) -> dict:
    _require_admin(x_admin_token, authorization)
    s = store()
    claims = s.claim_list(limit=100)
    return {'schema': 'fleet_live.v1', 'server_time': time.time(), 'counts': s.counts(), 'review': True,
            'external_participation': external_enabled(), 'registry': registry_projection(),
            'tasks': [_private_task(task) for task in s.task_list(limit=50)], 'events': s.events(0, 60),
            'frontier': [c for c in claims if c['status'] in ('tested_passed', 'accepted')],
            'graveyard': [c for c in claims if c['status'] in ('tested_failed', 'rejected', 'bounded_rejected')
                          or c['kind'] == 'refutation']}


page_router = APIRouter(tags=['fleet-pages'])


@page_router.get('/live', response_class=HTMLResponse)
def live_page() -> HTMLResponse:
    """独立静态页（deploy/fleet_live.html）：不依赖前端构建，中心直接托管。"""
    page = HERE / 'fleet_live.html'
    return HTMLResponse(page.read_text(encoding='utf-8'), headers={'Cache-Control': 'no-cache'})


@page_router.get('/join.md', response_class=PlainTextResponse)
def join_md_page(request: Request,
                 role: str = Query(default='analyst', pattern='^(planner|analyst|redteam|observer)$')) -> PlainTextResponse:
    return join_md(request, role)
