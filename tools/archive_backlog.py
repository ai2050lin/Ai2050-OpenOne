# -*- coding: utf-8 -*-
"""归档积压清理：列出未入库的日常测试，逐条判断能否补传，并在有凭据时补传。

背景：tests/{glm5,gpt5}/result/routine/<run>/review.json 里 archive_state 不是 server_verified 的运行，
有的当时没有管理员会话，有的撞上服务器空间不足（HTTP 507），有的本地产物已被清理。

plan 阶段只读、不需要凭据。每条运行归入一类：
  retryable      本地清单内的文件齐全 → 补传后可定稿
  oversize       同上，但总量超过 --max-gib → 默认不传，留给人工决定（服务器空间）
  sync_only      工作目录里已有与本地清单一致的服务器回执 → 服务器已入库，只是 record 没更新
  closed         服务器已定稿且已包含本地全部文件（结果文件当时就没有生成）→ 无需处理
  core_only      清单里有文件已丢失，但脚本、题目、协议、运行记录还在 → 只传还在的文件，摘要写明丢了什么
  unrecoverable  产物目录已不存在且记录目录没有最低复核包 → 无法补传

retry 阶段需要管理员令牌或会话。凭据只从环境变量 AI2050_RESEARCH_ADMIN_TOKEN /
AI2050_DIST_ADMIN_TOKEN / AI2050_RESEARCH_SESSION 或 --token-file 读取，不写进 URL、脚本或日志。
每条运行先向服务器读取现状再决定动作，不覆盖服务器已有的终态：
  未定稿            → 上传并定稿，状态按原始运行记录映射（interrupted / completed / failed）
  已定稿且内容相同  → 不重传，只把回执同步到本地记录
  已定稿且本地有新文件 → 走修订接口（同一执行状态，保留历史清单）
  已定稿但执行状态不同 → 不动，交给人工核对
小的先传；遇到 507（服务器空间不足）立即停止，本地数据一律保留。

用法（仓库根目录）：
  python -B tools/archive_backlog.py plan
  python -B tools/archive_backlog.py retry --token-file <受控路径> [--only run-xxxx ...]
  python -B tools/archive_backlog.py retry --token-file <受控路径> --core-only      # 超大运行只传核心件和小文件
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, cleanup_scratch, save as save_archive  # noqa: E402
from shared.dist_protocol.test_archive import CORE_ROLES, digest as spec_digest, file_sha  # noqa: E402

SUITES = ('glm5', 'gpt5')
GIB = 1024 ** 3
SMALL = 16 * 2 ** 20           # --core-only 时，这个大小以内的非核心文件照传
MIN_CORE = {'script', 'questions', 'protocol', 'reproducibility'}
ACTIONABLE = ('retryable', 'oversize', 'sync_only', 'closed', 'core_only')
LABEL = {'retryable': '可补传', 'oversize': '超大待定', 'sync_only': '已入库待同步', 'closed': '已终结',
         'core_only': '仅余核心件', 'unrecoverable': '无法补传'}


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def find_manifest(work: Path):
    """返回（清单路径, 是否需要重建）。不改盘。"""
    for c in (work / 'archive-files.json', work / 'artifacts.json'):
        if c.is_file():
            spec = load(c)
            if spec.get('schema') == 'research_test_files.v1':
                return c, False
    if (work / 'test.py').is_file():
        return work / 'archive-files.rebuilt.json', True
    return None, False


def rebuilt_entries(work: Path) -> list[dict]:
    entries = [{'path': n, 'role': r, 'retention': 'core'} for n, r in (
        ('test.py', 'script'), ('questions.jsonl', 'questions'), ('questions.json', 'questions'),
        ('protocol.json', 'protocol'), ('reproducibility.json', 'reproducibility'),
        ('output.log', 'log'), ('conclusion.json', 'results'), ('case_results.jsonl', 'case_results'))
        if (work / n).is_file()]
    extra = work / 'artifacts.json'
    if extra.is_file():
        entries.extend(load(extra).get('files') or [])
    return entries


def local_outcome(review: dict) -> tuple[str, bool]:
    """与 run_routine_test.py 相同的映射：状态只取 interrupted / completed / failed。"""
    if review.get('stop_reason'):
        return 'interrupted', False
    finished = review.get('returncode') == 0 and review.get('conclusion') is not None
    return ('completed' if finished else 'failed'), finished


def record_core(record: Path) -> bool:
    names = [p.name for p in record.iterdir() if p.is_file()]
    return 'test.py' in names and 'protocol.json' in names and any(n.startswith('questions') for n in names)


def core_manifest(record: Path) -> dict:
    """最低复核包：脚本、题目、协议、运行记录。不造任何当时没有的内容。"""
    q = next(p for p in record.iterdir() if p.is_file() and p.name.startswith('questions'))
    return {'manifest_dir': str(record), 'files': [
        {'path': 'test.py', 'role': 'script', 'retention': 'core'},
        {'path': q.name, 'role': 'questions', 'retention': 'core'},
        {'path': 'protocol.json', 'role': 'protocol', 'retention': 'core'},
        {'path': 'reproducibility.json', 'role': 'reproducibility', 'retention': 'core'}]}


def saved_receipt(record: Path, work: Path, run_id: str):
    for c in (record / 'server-receipt.json', work / 'server-receipt.json'):
        if c.is_file():
            receipt = load(c)
            if receipt.get('run_id') == run_id:
                return receipt
    return None


def classify(record: Path, max_bytes: int) -> dict:
    review = load(record / 'review.json')
    run_id = review.get('server_run_id') or ''
    row = {'record': record.name, 'suite': record.parents[2].name, 'run_id': run_id,
           'script': review.get('script'), 'status': review.get('status'),
           'outcome': local_outcome(review)[0],
           'archive_state': review.get('archive_state'), 'archive_error': review.get('archive_error', ''),
           'started_at': review.get('started_at', '')[:16]}
    scratch = review.get('scratch')
    work = Path(scratch) if scratch else None
    manifest, rebuilt = find_manifest(work) if work and work.is_dir() else (None, False)
    if manifest is None:
        if record_core(record):
            row.update({'class': 'core_only', 'core_from': 'record', 'missing': ['产物目录已不存在']})
        else:
            row.update({'class': 'unrecoverable', 'missing': ['产物目录已不存在，记录目录没有最低复核包'],
                        'note': '未登记，无法补传' if not run_id else '已登记但产物已清理；不在服务器上造空记录'})
        return row
    entries = rebuilt_entries(work) if rebuilt else load(manifest).get('files') or []
    files = [e for e in entries if e.get('retention') != 'scratch']
    present = [e for e in files if (manifest.parent / e['path']).is_file()]
    size = sum((manifest.parent / e['path']).stat().st_size for e in present)
    roles = {e['role'] for e in present}
    row.update(files=len(files), present=len(present), bytes=size, roles=sorted(roles),
               missing=[e['path'] for e in files if e not in present][:12], manifest=str(manifest))
    if rebuilt:
        row.update(core_from='scratch', rebuilt_files=present)
    if len(present) != len(files):
        row.update({'class': 'core_only' if MIN_CORE <= roles else 'unrecoverable',
                    'core_from': 'scratch', 'rebuilt_files': present})
        return row
    receipt = saved_receipt(record, manifest.parent, run_id) if run_id else None
    if receipt:
        have = {(a['name'], a['sha256']) for a in receipt.get('artifacts', []) if a.get('availability') == 'uploaded'}
        local = {(e['path'], file_sha(manifest.parent / e['path'])) for e in present}
        if local <= have:
            row['class'] = 'closed' if receipt.get('missing_core_roles') else 'sync_only'
            return row
    if size > max_bytes:
        row['class'] = 'oversize'
    elif MIN_CORE <= roles:
        row['class'] = 'retryable'
        row['expected'] = 'server_verified' if CORE_ROLES <= roles else 'missing_artifacts'
    else:
        row.update({'class': 'core_only', 'core_from': 'scratch', 'rebuilt_files': present})
    return row


def plan(max_bytes: int) -> list[dict]:
    rows = []
    for suite in SUITES:
        for record in sorted((ROOT / 'tests' / suite / 'result' / 'routine').glob('*')):
            if not (record / 'review.json').is_file():
                continue
            try:
                review = load(record / 'review.json')
            except (OSError, json.JSONDecodeError):
                continue
            if review.get('archive_state') == 'server_verified':
                continue
            try:
                rows.append(classify(record, max_bytes))
            except (OSError, KeyError, ValueError, StopIteration) as exc:
                rows.append({'record': record.name, 'suite': suite, 'class': 'unrecoverable',
                             'missing': ['检查失败: ' + str(exc)[:160]]})
    return rows


def chosen_manifest(row: dict, review: dict, record: Path, args):
    """决定本次要传的清单。只有 retry 阶段会落盘，且只写清单文件，不碰原始产物。"""
    work = Path(review['scratch']) if review.get('scratch') else None
    if row.get('rebuilt_files') is not None and row.get('core_from') == 'scratch':
        manifest = work / 'archive-files.rebuilt.json'
        save_archive(manifest, {'schema': 'research_test_files.v1', 'files': row['rebuilt_files']})
    elif row['class'] == 'core_only':
        cp = core_manifest(record)
        work = Path(cp['manifest_dir'])
        save_archive(work / 'reproducibility.json', review)  # 运行记录原样落一份，供清单引用
        manifest = work / 'archive-files.core-only.json'
        save_archive(manifest, {'schema': 'research_test_files.v1', 'files': cp['files']})
    else:
        manifest = Path(row['manifest'])
    entries = [e for e in load(manifest)['files'] if e['retention'] != 'scratch']
    left = []
    if row['class'] == 'oversize' and args.core_only and not args.include_oversize:
        keep = [e for e in entries if e['role'] in CORE_ROLES or (manifest.parent / e['path']).stat().st_size <= SMALL]
        left = [e for e in entries if e not in keep]
        manifest = manifest.parent / 'archive-files.core-only.json'
        save_archive(manifest, {'schema': 'research_test_files.v1', 'files': keep})
        entries = keep
    return manifest, entries, left


def summary_text(review: dict, row: dict, left: list[dict], manifest: Path) -> str:
    base = review.get('conclusion')
    if base is None:
        base = {'stop_reason': review.get('stop_reason'), 'returncode': review.get('returncode')}
    doc = {'archive_retry': {'tool': 'archive_backlog.py', 'at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                             'class': row['class'], 'original_archive_error': review.get('archive_error', '')},
           'result': base}
    if left:
        doc['not_archived'] = {'reason': '文件过大，未上传，仅保留在本机 %s' % manifest.parent,
                               'files': [{'path': e['path'], 'bytes': (manifest.parent / e['path']).stat().st_size}
                                         for e in left]}
    text = json.dumps(doc, ensure_ascii=False)
    if len(text) > 60000:
        doc['result'] = {'note': '结论过长，原件见 conclusion.json'}
        text = json.dumps(doc, ensure_ascii=False)
    return text


def sync(record: Path, review: dict, receipt: dict) -> None:
    save_archive(record / 'server-receipt.json', receipt)
    review['archive_state'] = receipt.get('archive_state')
    review['archive_retried_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    if receipt.get('missing_core_roles'):
        review['archive_missing_core_roles'] = receipt['missing_core_roles']
    else:
        review.pop('archive_missing_core_roles', None)
        review.pop('archive_error', None)   # 只在服务器确认完整后清除原错误
    if local_outcome(review)[1] and receipt.get('cleanup_allowed'):
        review['status'] = 'finished'       # 当初只因上传失败被降级为 incomplete
    save_archive(record / 'review.json', review)


def retry(rows: list[dict], args) -> int:
    try:
        client = Client(args.center, args.token_file)
    except ValueError as exc:
        raise SystemExit(str(exc) + '；plan 子命令不需要凭据') from None
    done = already = skipped = failed = 0
    order = sorted(rows, key=lambda r: (r.get('bytes') is None, r.get('bytes') or 0, r['record']))
    for row in order:
        if args.only and row['record'] not in args.only:
            continue
        record = ROOT / 'tests' / row['suite'] / 'result' / 'routine' / row['record']
        if row['class'] not in ACTIONABLE:
            print('SKIP %s %s %s' % (LABEL['unrecoverable'], row['record'], row.get('note', row.get('missing'))), flush=True)
            continue
        if row['class'] == 'oversize' and not (args.include_oversize or args.core_only):
            print('SKIP %s %s %.2f GiB（需 --include-oversize 或 --core-only）' % (
                LABEL['oversize'], row['record'], row['bytes'] / GIB), flush=True)
            skipped += 1
            continue
        review = load(record / 'review.json')
        run_id = review.get('server_run_id')
        if not run_id:
            print('SKIP 未登记 %s（没有服务器运行号，不在服务器上补造记录）' % row['record'], flush=True)
            skipped += 1
            continue
        try:
            run = client.request('/runs/' + run_id)
            manifest, entries, left = chosen_manifest(row, review, record, args)
            status, _ = local_outcome(review)
            parent = ''
            if run.get('final'):
                if run.get('state') != status:
                    print('SKIP %s 服务器终态为 %s，本地运行记录对应 %s；终态不可改，需人工核对' % (
                        row['record'], run.get('state'), status), flush=True)
                    skipped += 1
                    continue
                local = {(e['path'], file_sha(manifest.parent / e['path'])) for e in entries}
                have = {(a['name'], a['sha256']) for a in run['final'].get('artifacts', [])
                        if a.get('availability') == 'uploaded'}
                if local <= have:
                    sync(record, review, client.request('/runs/%s/receipt?verify=true' % run_id))
                    already += 1
                    print('ALREADY %s 服务器已含本地全部文件，回执已同步' % row['record'], flush=True)
                    continue
                parent = spec_digest(run['final'])
            receipt = client.submit(run_id, manifest, status, summary_text(review, row, left, manifest), parent)
            sync(record, load(record / 'review.json'), receipt)
            if args.clean_scratch and receipt.get('cleanup_allowed'):
                try:
                    removed = cleanup_scratch(manifest, receipt)['bytes_removed']
                    print('  已按清单清理 %d 字节临时文件' % removed, flush=True)
                except (ValueError, OSError) as exc:
                    print('  临时文件未清理：%s' % exc, flush=True)
            done += 1
            print('DONE %s -> %s（%s）%s' % (row['record'], receipt.get('archive_state'), status,
                                           '，%d 个大文件未传' % len(left) if left else ''), flush=True)
        except (ValueError, OSError, RuntimeError) as exc:
            failed += 1
            review = load(record / 'review.json')
            review['archive_error'] = 'retry: ' + str(exc)
            save_archive(record / 'review.json', review)
            print('FAILED %s: %s' % (row['record'], exc), flush=True)
            if 'HTTP 404' in str(exc):
                print('  服务器上没有这个运行号（可能从未登记成功或数据库已恢复到旧备份）。', flush=True)
            elif 'HTTP 422' in str(exc):
                print('  多为运行归属不符（当初用另一种凭据登记）或清单不合规；本地数据保留。', flush=True)
            elif 'HTTP 409' in str(exc):
                print('  服务器已有不同的终态；本地数据保留。', flush=True)
            if 'HTTP 507' in str(exc):
                print('服务器空间不足，停止本批；本地数据保留。', flush=True)
                break
    print('补传 %d 条，已入库同步 %d 条，跳过 %d 条，失败 %d 条' % (done, already, skipped, failed))
    return 0 if not failed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--center', default='https://server.ai2050.com')
    ap.add_argument('--token-file', type=Path)
    ap.add_argument('--max-gib', type=float, default=2.0)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--include-oversize', action='store_true')
    ap.add_argument('--core-only', action='store_true')
    ap.add_argument('--clean-scratch', action='store_true')
    ap.add_argument('command', nargs='?', default='plan', choices=['plan', 'retry'])
    args = ap.parse_args()
    rows = plan(int(args.max_gib * GIB))
    if args.command == 'retry':
        return retry(rows, args)
    out = ROOT / 'tests' / 'glm5' / 'result' / ('archive_backlog_plan_%s.json' % time.strftime('%Y%m%d'))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8', newline='')
    total = {}
    for r in rows:
        size = ('%.1f MiB' % (r['bytes'] / 2 ** 20)) if r.get('bytes') is not None else ''
        extra = r.get('expected', '')
        if r['class'] == 'oversize':
            extra = '需 %.1f GiB 服务器空间' % (r['bytes'] / GIB)
        print('%-8s %-11s %-6s %-34s %-17s %s %s %s' % (
            LABEL.get(r['class'], r['class']), r['class'], r.get('suite', ''), r['record'][:34],
            str(r.get('archive_state')), extra, size, r.get('script', '')), flush=True)
        bucket = total.setdefault(r['class'], [0, 0])
        bucket[0] += 1
        bucket[1] += r.get('bytes') or 0
    print('---')
    for name, (count, size) in sorted(total.items()):
        print('%s（%s）：%d 条，%.2f GiB' % (LABEL.get(name, name), name, count, size / 2 ** 30))
    ready = [r for r in rows if r['class'] == 'retryable']
    print('立即可补传且可完整入库：%d 条，%.2f GiB' % (
        len([r for r in ready if r.get('expected') == 'server_verified']),
        sum(r['bytes'] for r in ready if r.get('expected') == 'server_verified') / 2 ** 30))
    print('清单 -> %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
