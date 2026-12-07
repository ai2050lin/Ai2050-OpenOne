#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fleet_planner —— 规划席位（planner）的常驻循环。由人启动，不依赖任何对话会话。

每个周期：
    心跳 → 读中心状态与 Registry 当前瓶颈 → 写 plan_request.json → 取回方案 → 校验后提交带合同的任务
    → 把已完成任务的检验结果写成 closeout 草稿。

两种「大脑」：
    文件交接（缺省）：把 plan_request.json 写进 --handoff-dir，等任何智能体工具写回 plan_response.json。
    接口模式：--llm-url 指向 OpenAI 兼容的 chat/completions，直接请求 JSON 方案。

边界（与 ai2050_research_os/README.md §11.6 一致）：
    * planner 只能提交「候选任务」，服务端要求合同四要素齐全；GPU 申请默认进入 proposed，等管理员批准。
    * 不写 Registry，不写 MEMO。closeout 只是草稿文件，由研究者决定是否采纳。
    * 任何失败只记日志，下一周期重试。

用法：
    python deploy/fleet_planner.py --server http://127.0.0.1:5010 --label planner-1 --handoff-dir D:/ai2050_fleet
    python deploy/fleet_planner.py --server http://127.0.0.1:5010 --label planner-1 --once
    python deploy/fleet_planner.py ... --llm-url https://host/v1/chat/completions --llm-model NAME
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import node_agent as A  # noqa: E402  复用 http_json / with_retry / log / 凭据路径

SCHEMA_REQUEST = 'fleet_plan_request.v1'
SCHEMA_RESPONSE = 'fleet_plan_response.v1'
KINDS = ('analysis', 'redteam', 'interpretation', 'gpu_request')
CONTRACT_FIELDS = ('hypothesis', 'prediction', 'pass_criteria', 'fail_criteria')
ROLES = ('planner', 'analyst', 'redteam', 'observer')

RULES = [
    '你提交的是候选，不是结论；Registry 是唯一事实源，你无法修改它。',
    '解释必须附带对指定留出集的逐条预测；没有预测的解释不算完成。',
    '「答案已经存在」不是事实。允许并鼓励提出可能失败的判别性任务；允许写「无法解释」。',
    '不得改变研究对象、正式门槛或启动新 Campaign；这些必须由研究者人工确认。',
    'GPU 实验只能以 gpu_request 提出，由管理员批准后走 Work Unit 链路。',
]

SYSTEM_PROMPT = (
    '你是 AI2050 机制可解释性研究集群的规划席位。你的任务是把当前研究瓶颈拆成少量可判别的候选任务。'
    '只输出一个 JSON 对象，不要输出其他文字：'
    '{"say": "一句话说明本轮思路", "tasks": [{"kind": "analysis|redteam|interpretation|gpu_request", '
    '"title": "...", "spec": {}, "contract": {"hypothesis": "...", "prediction": "...", "pass_criteria": "...", '
    '"fail_criteria": "...", "heldout_set": "解释检验必填", "target_claim": "红队必填", '
    '"rule": {"path": "metrics.x", "op": ">=", "value": 0.7}}}], "closeout_draft": "有已完成任务时写，可为空字符串"}。'
    '任务数量不超过给定上限。优先提出最可能证伪当前解释的任务。'
)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(path)


def registry_summary(path: Optional[Path]) -> Dict[str, Any]:
    """本地 Registry 的只读摘要；不存在时返回空，不猜。"""
    if not path:
        return {}
    project = _read_json(path / 'project.json', {})
    hyps = _read_json(path / 'hypotheses.json', [])
    if not project:
        return {}
    return {'project': {k: project.get(k) for k in (
        'active_campaign_id', 'latest_recorded_phase', 'current_bottleneck', 'next_decision', 'auto_continue')},
        'hypotheses': [{k: h.get(k) for k in ('id', 'name', 'status', 'claim', 'unique_predictions', 'death_criteria')}
                       for h in hyps if isinstance(h, dict) and h.get('status') in
                       ('candidate', 'discovery_supported', 'confirmation_supported', 'local_survivor', 'global_survivor')]}


class Planner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.server = args.server.rstrip('/')
        self.data_dir = Path(args.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.creds: Dict[str, Any] = {}
        self.seat_id = ''
        self.last_closeout = 0.0
        # 「上一轮请求」的时间与「已消费回写」的 mtime 跨进程持久化：--once 多次运行时不会反复消费同一份旧回写。
        state = _read_json(self.data_dir / 'plan_state.json', {})
        self.request_ts = float(state.get('request_ts') or 0.0)          # 上一轮 plan_request.json 写出的时间
        self.consumed_mtime = float(state.get('consumed_mtime') or 0.0)  # 最近一次消费的 plan_response.json 的 mtime（精确比较）

    def _save_state(self) -> None:
        _write_json(self.data_dir / 'plan_state.json',
                    {'request_ts': self.request_ts, 'consumed_mtime': self.consumed_mtime})

    # ---------- 接入 ----------
    def ensure_identity(self) -> None:
        p = A.creds_path(self.data_dir)
        creds = _read_json(p, {})
        if creds.get('server') != self.server or not creds.get('node_token'):
            _, resp = A.http_json(self.server + '/api/nodes/register', 'POST',
                                  {'name': f'agent-{self.args.label}', 'gpu': '', 'model': '', 'dtype': ''})
            creds = {'server': self.server, **resp}
            _write_json(p, creds)
            A.log(f'已注册节点 {resp["node_id"]}')
        self.creds = creds
        seat_file = self.data_dir / 'fleet_seat.json'
        seat = _read_json(seat_file, {})
        if not seat.get('seat_id'):
            _, seat = A.http_json(self.server + '/api/fleet/seats', 'POST', {
                'label': self.args.label, 'role': 'planner', 'provider': self.args.provider,
                'model': self.args.model, 'prompt_version': self.args.prompt_version}, token=self.token())
            _write_json(seat_file, seat)
            A.log(f'已创建规划席位 {seat["seat_id"]}')
        self.seat_id = seat['seat_id']

    def token(self) -> str:
        return self.creds['node_token']

    def heartbeat(self, status: str = 'idle') -> None:
        try:
            A.http_json(self.server + f'/api/fleet/seats/{self.seat_id}', 'PUT',
                        {'status': status, 'busy_task_id': ''}, token=self.token())
        except Exception as e:
            A.log(f'心跳失败：{e}')

    def say(self, text: str) -> None:
        try:
            A.http_json(self.server + '/api/fleet/events', 'POST', {'seat_id': self.seat_id, 'text': text[:2000]},
                        token=self.token())
        except Exception as e:
            A.log(f'发言失败：{e}')

    # ---------- 上下文 ----------
    def gather(self) -> Dict[str, Any]:
        _, state = A.http_json(self.server + '/api/fleet/state')
        _, tasks = A.http_json(self.server + '/api/fleet/tasks?limit=200', token=self.token())
        rows = (tasks or {}).get('tasks') or []
        # 已有未完成且标题相同的任务不重复提交
        open_titles = {t['title'] for t in rows if t['status'] not in ('done', 'failed', 'cancelled')}
        done = [{'task_id': t['task_id'], 'kind': t['kind'], 'title': t['title'], 'status': t['status'],
                 'verdict': ((t.get('result') or {}).get('verdict') or {}),
                 'claim_id': (t.get('result') or {}).get('claim_id', '')}
                for t in rows if t['status'] in ('done', 'failed')]
        return {
            'schema': SCHEMA_REQUEST, 'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'registry': registry_summary(Path(self.args.registry) if self.args.registry
                                         else REPO / 'ai2050_research_os' / 'registry'),
            'registry_source': '本地 ai2050_research_os/registry（只读）；中心上的 /api/fleet/registry 是同一来源的投影',
            'counts': (state or {}).get('counts'), 'open_titles': sorted(open_titles),
            'heldout': [],
            'recent_claims': [],
            'done_tasks': done[-40:], 'rules': RULES, 'max_tasks': self.args.max_tasks,
            'output_format': {'file': 'plan_response.json', 'schema': SCHEMA_RESPONSE,
                              'fields': ['say', 'tasks', 'closeout_draft']},
        }

    # ---------- 方案 ----------
    def fetch_plan(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.args.llm_url:
            return self._plan_from_llm(request)
        handoff = Path(self.args.handoff_dir)
        req_path, resp_path = handoff / 'plan_request.json', handoff / 'plan_response.json'
        # 回写针对的是「上一轮」的请求：先记下上一轮请求的时间，再写本轮请求，
        # 否则 --handoff-wait 0 时回写永远比最新请求旧，会被当成过期而忽略。
        previous = self.request_ts
        self.request_ts = time.time()
        self._save_state()
        _write_json(req_path, request)
        A.log(f'已写入 {req_path}；等待 {resp_path}')
        deadline = time.time() + max(0.0, self.args.handoff_wait)
        while True:
            if resp_path.is_file():
                mtime = resp_path.stat().st_mtime
                # 回写必须比上一轮请求新（留 1 秒文件时间粒度），且严格新于最近一次已消费的回写。
                if mtime >= previous - 1 and mtime > self.consumed_mtime:
                    plan = _read_json(resp_path, None)
                    if isinstance(plan, dict):
                        self.consumed_mtime = mtime
                        self.request_ts = time.time()
                        self._save_state()
                        return plan
            if time.time() >= deadline:
                return None
            time.sleep(5)

    def _plan_from_llm(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        key = os.environ.get(self.args.llm_key_env, '')
        body = {'model': self.args.llm_model,
                'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                             {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)}],
                'temperature': 0.2}
        req = urllib.request.Request(self.args.llm_url, data=json.dumps(body).encode('utf-8'), method='POST')
        req.add_header('Content-Type', 'application/json')
        if key:
            req.add_header('Authorization', f'Bearer {key}')
        with urllib.request.urlopen(req, timeout=self.args.llm_timeout) as r:
            payload = json.loads(r.read().decode('utf-8'))
        text = payload['choices'][0]['message']['content']
        if text.strip().startswith('```'):
            text = text.strip().strip('`')
            text = text[text.index('{'):]
        return json.loads(text[text.index('{'):text.rindex('}') + 1])

    @staticmethod
    def validate(plan: Dict[str, Any], max_tasks: int) -> List[Dict[str, Any]]:
        out = []
        for t in (plan.get('tasks') or [])[:max_tasks]:
            contract = t.get('contract') if isinstance(t, dict) else None
            if not isinstance(t, dict) or t.get('kind') not in KINDS or not isinstance(t.get('title'), str):
                A.log(f'丢弃不合法任务：{str(t)[:120]}')
                continue
            if not isinstance(contract, dict) or any(not str(contract.get(k) or '').strip() for k in CONTRACT_FIELDS):
                A.log(f'丢弃合同不完整的任务：{t["title"]}')
                continue
            if t['kind'] == 'interpretation' and not contract.get('heldout_set'):
                A.log(f'丢弃缺少 heldout_set 的解释检验任务：{t["title"]}')
                continue
            if t['kind'] == 'redteam' and not contract.get('target_claim'):
                A.log(f'丢弃缺少 target_claim 的红队任务：{t["title"]}')
                continue
            card = {'kind': t['kind'], 'title': t['title'][:200], 'spec': t.get('spec') or {}, 'contract': contract}
            for key in ('phase', 'depends_on'):
                if key in t:
                    card[key] = t[key]
            out.append(card)
        return out

    def submit(self, tasks: List[Dict[str, Any]], open_titles: set) -> int:
        n = 0
        for t in tasks:
            if t['title'] in open_titles:
                continue
            if self.args.dry_run:
                A.log(f'[dry-run] 将提交 {t["kind"]}：{t["title"]}')
                n += 1
                continue
            try:
                st, made = A.http_json(self.server + '/api/fleet/tasks', 'POST', dict(t, seat_id=self.seat_id),
                                       token=self.token())
                A.log(f'已提交 {made["task_id"]}（{made["status"]}）：{t["title"]}')
                n += 1
            except Exception as e:
                A.log(f'提交失败 {t["title"]}：{e}')
        return n

    # ---------- 草稿 ----------
    def write_closeout(self, plan: Optional[Dict[str, Any]], request: Dict[str, Any]) -> Optional[Path]:
        stamp = time.time()
        done = request.get('done_tasks') or []
        if not self.args.handoff_dir or stamp - self.last_closeout < 3600 or (not done and not (plan or {}).get('closeout_draft')):
            return None
        self.last_closeout = stamp
        when = time.strftime('%Y-%m-%d %H:%M')
        lines = [f'# 研究集群 closeout 草稿 [{when}]', '',
                 '> 这是规划席位生成的草稿，不是研究记录。采纳前需研究者审阅；MEMO 仍由研究者追加。', '',
                 '## Registry 投影（只读）', '', '```json', json.dumps(request.get('registry') or {}, ensure_ascii=False, indent=1),
                 '```', '', '## 已完成任务的检验结果', '',
                 '| 任务 | 类型 | 标题 | 裁决 | 主张 |', '| --- | --- | --- | --- | --- |']
        for t in done:
            v = t['verdict'] or {}
            lines.append(f'| {t["task_id"]} | {t["kind"]} | {t["title"]} | {v.get("verdict", "")} | {t["claim_id"]} |')
        if plan and plan.get('closeout_draft'):
            lines += ['', '## 规划席位的草稿文字', '', str(plan['closeout_draft'])]
        lines += ['', '## 严格审视', '', '- 机器检验只覆盖合同里有规则的部分；其余为人工审阅。',
                  '- 通过检验的解释是「未被证伪」，不是「已确认」；需在未见数据与第二个模型上复现。', '']
        out = Path(self.args.handoff_dir) / f'closeout_draft_{time.strftime("%Y%m%d_%H%M%S")}.md'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text('\n'.join(lines), encoding='utf-8')
        return out

    # ---------- 周期 ----------
    def cycle(self) -> None:
        self.heartbeat('working')
        request = self.gather()
        plan = self.fetch_plan(request)
        if not isinstance(plan, dict):
            A.log('本轮没有取回方案')
            return
        if isinstance(plan.get('say'), str) and plan['say'].strip() and not self.args.dry_run:
            self.say(plan['say'])
        tasks = self.validate(plan, self.args.max_tasks)
        n = self.submit(tasks, set(request.get('open_titles') or []))
        draft = self.write_closeout(plan, request)
        if draft:
            A.log(f'closeout 草稿已写入 {draft}（未写入 MEMO）')
        A.log(f'本轮提交 {n} 个任务')

    def run(self) -> None:
        self.ensure_identity()
        A.log(f'规划席位 {self.seat_id} · server={self.server} · '
              + (f'llm={self.args.llm_model}' if self.args.llm_url else f'handoff={self.args.handoff_dir}'))
        while True:
            try:
                self.cycle()
                self.heartbeat('idle')
            except KeyboardInterrupt:
                raise
            except Exception as e:
                A.log(f'周期出错：{e}')
            if self.args.once:
                break
            time.sleep(self.args.interval)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description='AI2050 研究集群规划席位')
    ap.add_argument('--server', default=os.environ.get('AI2050_DIST_SERVER', 'http://127.0.0.1:5010'))
    ap.add_argument('--data-dir', default=str(Path(os.environ.get('AI2050_HOME') or Path.home() / '.ai2050') / 'planner'))
    ap.add_argument('--label', default='planner-' + str(os.getpid()))
    ap.add_argument('--provider', default='file-handoff')
    ap.add_argument('--model', default='')
    ap.add_argument('--prompt-version', default='fleet_planner.v1')
    ap.add_argument('--handoff-dir', default='', help='plan_request.json / plan_response.json / closeout 草稿所在目录')
    ap.add_argument('--handoff-wait', type=float, default=0, help='文件交接模式下等待回写的秒数（0 = 写完请求就返回）')
    ap.add_argument('--registry', default='', help='ai2050_research_os/registry 目录（缺省自动定位仓库内目录）')
    ap.add_argument('--llm-url', default='', help='OpenAI 兼容的 chat/completions 地址；不填则用文件交接')
    ap.add_argument('--llm-model', default='')
    ap.add_argument('--llm-key-env', default='AI2050_FLEET_LLM_KEY')
    ap.add_argument('--llm-timeout', type=float, default=120.0)
    ap.add_argument('--max-tasks', type=int, default=5, help='每个周期最多提交的任务数')
    ap.add_argument('--interval', type=float, default=600.0)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='只写 plan_request.json 与日志，不向中心提交任务')
    ap.add_argument('cmd', nargs='?', default='run', choices=['run'], help='保留：将来加 status / closeout 子命令')
    args = ap.parse_args()
    if args.llm_url and not args.llm_model:
        raise SystemExit('--llm-url 需要同时给 --llm-model')
    if not args.llm_url and not args.handoff_dir:
        args.handoff_dir = str(Path(args.data_dir) / 'handoff')
    Planner(args).run()


if __name__ == '__main__':
    main()
