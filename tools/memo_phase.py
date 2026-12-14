# -*- coding: utf-8 -*-
"""Phase 编号的唯一分配入口（所有会话、所有代理共用）。

问题：多份 MEMO 并行追加时，各自取“自己看得见的最大号 + 1”，会得到同一个号
（2026-11-29/30 实测：3599、3619、3649 各出现两条不同内容的记录）。

做法：
  1. 取号时先拿文件锁，再对「现役 MEMO 的全部标题 + 预留账本」取最大号加一，
     把预留写进 research/phase_allocations.jsonl 后才放锁。
  2. 落盘时在锁内再核对一次：号已被别人用掉就中止，重新取号。
  3. 正文只写到 --target 指定的文件。2026-12-09 起研究记录唯一现役文件是
     research/glm5/docs/AGI_GLM5_MEMO.md；默认不再向其他 MEMO 写索引占位
     （「（索引）正文在…」的跨文件引用已废止）。确需补索引时显式加 --stub。

用法（仓库根目录）：
  python tools/memo_phase.py check
  python tools/memo_phase.py next --title "标题"
  python tools/memo_phase.py append --phase N --body 正文.md --target glm5
  python tools/memo_phase.py append --phase N --body 正文.md --target glm5 --stub

正文文件里的 {N} 会替换成编号。标题行由本工具生成（## Phase N: 标题 [yyyy-mm-dd hh:mm]）。
正文首行若自带同号 Phase 标题（判决标题写法），则以正文标题为准生成唯一标题行；
否则正文不要再写标题行（2026-12-14 起双标题 bug 已修，历史条目仍需手工清理）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = {
    'glm5': 'research/glm5/docs/AGI_GLM5_MEMO.md',
    'gpt5': 'research/gpt5/docs/AGI_GPT5_MEMO.md',
}
ALLOC = ROOT / 'research' / 'phase_allocations.jsonl'
LOCK = ROOT / 'research' / '.phase_alloc.lock'
HEAD = re.compile(r'^#{1,4} Phase[ _-]?(\d+)(-[0-9a-zA-Z]+)?', re.M)


try:
    import msvcrt

    def _lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
except ImportError:  # POSIX
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class Lock:
    """操作系统级独占锁：锁文件常驻、不删除；持有它的进程一结束（包括崩溃）锁就自动释放。

    不用「建锁文件 / 删锁文件」的做法，是因为有些运行环境会拦截删除，残锁会把取号入口卡住。
    """
    WAIT_SECONDS = 10

    def __enter__(self) -> 'Lock':
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(LOCK), os.O_CREAT | os.O_RDWR)
        deadline = time.monotonic() + self.WAIT_SECONDS
        while True:
            try:
                _lock(self._fd)
                return self
            except OSError:
                if time.monotonic() > deadline:
                    os.close(self._fd)
                    raise SystemExit('拿不到编号锁：%s（有别的会话正在取号或落盘）' % LOCK) from None
                time.sleep(0.05)

    def __exit__(self, *exc) -> None:
        try:
            _unlock(self._fd)
        except OSError:
            pass   # 进程退出时系统总会收回这把锁
        os.close(self._fd)


def _headings(path: Path) -> list[tuple[int, str, str]]:
    try:
        text = path.read_bytes().decode('utf-8', errors='ignore')
    except OSError:
        return []
    out = []
    for m in HEAD.finditer(text):
        line = text[m.start():text.find('\n', m.start()) if text.find('\n', m.start()) > 0 else len(text)].strip()
        out.append((int(m.group(1)), line, path.as_posix(), m.group(2) or ''))
    return out


def all_headings() -> list[tuple[int, str, str, str]]:
    rows = []
    for rel in LIVE.values():
        rows.extend(_headings(ROOT / rel))
    return rows


def reservations() -> list[dict]:
    rows = []
    if ALLOC.exists():
        for line in ALLOC.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def max_number() -> int:
    n = 0
    for num, _, _, _ in all_headings():
        n = max(n, num)
    for r in reservations():
        n = max(n, int(r.get('phase') or 0))
    return n


def _norm(title: str) -> str:
    return re.sub(r'[\s`_\-—：:，,。.（）()\[\]【】]+', '', title).lower()


def cmd_check(args) -> int:
    rows = all_headings()
    by_num = {}
    for num, line, path, sub in rows:
        title = re.sub(r'^#+\s*Phase[ _-]?\d+(-[0-9a-zA-Z]+)?[:：.]?\s*', '', line)
        title = re.sub(r'\s*\[[^\]]*\]\s*$', '', title)
        by_num.setdefault((num, sub), []).append((title, path))
    collisions = {}
    for (num, sub), items in by_num.items():
        distinct = {}
        for title, path in items:
            distinct.setdefault(_norm(title), []).append(path)
        if len(distinct) > 1:
            collisions['%d%s' % (num, sub)] = [{'title': t[:70], 'files': sorted(set(p))} for t, p in distinct.items()]
    have = {num for num, _, _, _ in rows}
    top = max(have or [0])
    missing = [n for n in range(3000, top + 1) if n not in have]
    dup_same = {'%d%s' % k: len(v) for k, v in by_num.items() if len(v) > 1 and ('%d%s' % k) not in collisions}
    out = {
        'max_phase': max_number(),
        'live_files': LIVE,
        'headings_per_file': {k: sum(1 for _, _, p, _ in rows if p.endswith(v)) for k, v in LIVE.items()},
        'collisions_same_number_different_content': collisions,
        'numbers_missing_from_all_live_files': missing,
        'same_entry_mirrored_in_two_files': dup_same,
        'reservations': len(reservations()),
        'unwritten_reservations': [r for r in reservations()
                                  if int(r.get('phase') or 0) > max([n for n, _, _, _ in rows] or [0])] if rows else [],
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def cmd_next(args) -> int:
    with Lock():
        n = max_number() + 1
        rec = {'phase': n, 'title': args.title, 'target': args.target, 'note': args.note,
               'reserved_at': datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid()}
        with open(ALLOC, 'a', encoding='utf-8', newline='') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(json.dumps(rec, ensure_ascii=False))
    return 0


def _append_bytes(path: Path, data: bytes) -> None:
    raw = path.read_bytes() if path.exists() else b''
    before = len(raw)
    head = raw[:3]
    sep = b'' if (not raw or raw.endswith(b'\n\n')) else (b'\n' if raw.endswith(b'\n') else b'\n\n')
    with open(path, 'ab') as f:
        f.write(sep + data)
        f.flush()
    after = path.read_bytes()
    if (len(after) != before + len(sep) + len(data) or (before and after[:3] != head)
            or after[:before] != raw):
        raise SystemExit('落盘校验失败：%s' % path)


def _write_stubs(phase: int, title: str, ts: str, skip: str) -> list[str]:
    target = LIVE[skip]
    written = []
    for key, rel in LIVE.items():
        if key == skip:
            continue
        stub = ('\n## Phase %d: %s [%s]\n\n（索引）正文在 `%s` 同号条目。\n'
                % (phase, title, ts, target)).encode('utf-8')
        _append_bytes(ROOT / rel, stub)
        written.append((ROOT / rel).as_posix())
    return written


def cmd_append(args) -> int:
    target = LIVE[args.target]
    body = Path(args.body).read_text(encoding='utf-8').replace('\r\n', '\n').strip('\n')
    # 正文自带同号标题时采用其标题（判决标题优先于预留标题），不再生成第二条——
    # 修复 2026-12-12 起的「双标题」工程债（历史 4152-4163 均需手工清理）。
    first = body.split('\n', 1)[0].strip()
    m = re.match(r'^#{1,4} Phase[ _-]?%d(?:-[0-9a-zA-Z]+)?[:：.]\s*(.+?)\s*\[[^\]]*\]\s*$'
                 % args.phase, first)
    body_title_from_body = None
    if m:
        body_title_from_body = m.group(1).strip()
        body = body.split('\n', 1)[1].strip('\n') if '\n' in body else ''
    with Lock():
        taken = [(line, p) for num, line, p, _ in all_headings() if num == args.phase]
        if taken:
            raise SystemExit('Phase %d 已被使用，中止落盘：%s' % (args.phase, taken))
        ts = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')
        title = (body_title_from_body
                 or args.title
                 or next((r['title'] for r in reservations() if r.get('phase') == args.phase), ''))
        if not title:
            raise SystemExit('缺标题：正文首行带同号标题、或用 --title、或先经 next 预留')
        heading = '## Phase %d: %s [%s]' % (args.phase, title, ts)
        text = body.replace('{N}', str(args.phase)).replace('{TS}', ts)
        target_path = ROOT / target
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = ('\n' + heading + '\n\n' + text + '\n').encode('utf-8')
        _append_bytes(target_path, payload)
        written = [target_path.as_posix()]
        if args.stub:
            written += _write_stubs(args.phase, title, ts, args.target)
    # 磁盘回读：标题在文件里只出现一次，且本次写入的全部字节都在文件里
    raw = target_path.read_bytes()
    mark = heading.encode('utf-8')
    ok = raw.count(mark) == 1 and payload in raw
    print(json.dumps({'phase': args.phase, 'heading': heading, 'written': written, 'disk_readback_ok': ok},
                     ensure_ascii=False, indent=1))
    return 0 if ok else 3


def cmd_stub(args) -> int:
    """正文已在目标文件里（例如改号后），只在另两份现役 MEMO 补索引行。"""
    with Lock():
        rows = [(num, line, p) for num, line, p, _ in all_headings() if num == args.phase]
        if not rows:
            raise SystemExit('Phase %d 在任何现役 MEMO 里都找不到，先改正文标题' % args.phase)
        others = [p for _, _, p in rows if not p.endswith(LIVE[args.target])]
        if others and not args.force:
            raise SystemExit('Phase %d 已出现在 %s，拒绝再写索引（确认不是撞号后用 --force）' % (args.phase, others))
        ts = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')
        written = _write_stubs(args.phase, args.title, ts, args.target)
    print(json.dumps({'phase': args.phase, 'stub_written_to': written}, ensure_ascii=False, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    p = sub.add_parser('next')
    p.add_argument('--title', required=True)
    p.add_argument('--target', default='glm5', choices=list(LIVE))
    p.add_argument('--note', default='')
    p = sub.add_parser('append')
    p.add_argument('--phase', type=int, required=True)
    p.add_argument('--body', required=True)
    p.add_argument('--target', default='glm5', choices=list(LIVE))
    p.add_argument('--title', default='')
    p.add_argument('--stub', action='store_true',
                   help='显式要求时才向其他 MEMO 追加索引占位（默认不写，2026-12-09 起）')
    p.add_argument('--no-stub', action='store_true',
                   help='已废弃的兼容开关：默认就不写索引占位，此开关无效果')
    p = sub.add_parser('stub')
    p.add_argument('--phase', type=int, required=True)
    p.add_argument('--title', required=True)
    p.add_argument('--target', default='glm5', choices=list(LIVE))
    p.add_argument('--force', action='store_true')
    args = ap.parse_args()
    return {'check': cmd_check, 'next': cmd_next, 'append': cmd_append, 'stub': cmd_stub}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
