# -*- coding: utf-8 -*-
"""合并主线研究记录到 research/glm5/docs/AGI_GLM5_MEMO.md（一次性整理脚本）。

输入三份文件（只读，写前已有 .bak_consolidate_20261209_0311 备份）：
  1. research/glm5/docs/AGI_GLM5_MEMO.md        —— 合并目标（146 条，124 条为索引占位）
  2. research/gpt5/docs/AGI_GPT5_MEMO.md        —— 现役主线全文（562 条，9 条为索引占位）
  3. research/glm5/docs/AGI_GPT5_MEMO.md        —— 镜像（174 条，含 17 条独有条目）

规则：
  - 同号条目：全文优先于索引占位；来源优先级 glm5 > gpt5 > mirror。
  - 输出按 Phase 号排序（含 .1 子号排在同号整数之后）。
  - 保留 glm5 memo 的文件头（BOM + 前言）。
  - gpt5 memo 中的 9 条索引占位用合并后的全文回填（文件其余部分原样保留、顺序不变）。
输出报告：tests/glm5_temp/consolidate_report.txt
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    'glm5': ROOT / 'research/glm5/docs/AGI_GLM5_MEMO.md',
    'gpt5': ROOT / 'research/gpt5/docs/AGI_GPT5_MEMO.md',
    'mirror': ROOT / 'research/glm5/docs/AGI_GPT5_MEMO.md',
}
OUT_REPORT = ROOT / 'tests/glm5_temp/consolidate_report.txt'

HEAD = re.compile(r'(?m)^#{1,4} Phase[ _]?(\d+)(\.\d+)?([:：.]?[ \t].*)$')
STUB_MARK = '（索引）正文在'


def parse(path: Path):
    raw = path.read_bytes()
    bom = raw.startswith(b'\xef\xbb\xbf')
    text = raw.decode('utf-8-sig').replace('\r\n', '\n')
    matches = list(HEAD.finditer(text))
    entries = {}
    order = []
    dups = []
    for i, m in enumerate(matches):
        key = (int(m.group(1)), int((m.group(2) or '.0').lstrip('.')))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start():end].strip('\n')
        if key in entries:
            dups.append(key)
            if len(body) > len(entries[key]):
                entries[key] = body
        else:
            entries[key] = body
            order.append(key)
    header = text[:matches[0].start()].strip('\n') if matches else ''
    return {'bom': bom, 'header': header, 'entries': entries, 'order': order, 'dups': dups}


def is_stub(body: str) -> bool:
    return STUB_MARK in '\n'.join(body.split('\n')[:6])


def main() -> int:
    data = {k: parse(v) for k, v in FILES.items()}
    lines = []

    for k, d in data.items():
        stubs = [key for key, body in d['entries'].items() if is_stub(body)]
        lines.append('[%s] 条目=%d 占位=%d 重复号=%s BOM=%s'
                     % (k, len(d['entries']), len(stubs), d['dups'] or '无', d['bom']))
        if stubs:
            lines.append('  占位号: ' + ' '.join(str(a) + ('.%d' % b if b else '') for a, b in sorted(stubs)))

    # ---- 合并 ----
    merged = {}      # key -> full body text
    source = {}      # key -> 来源
    stub_left = []   # key -> list of (src, stub body)
    for src in ('glm5', 'gpt5', 'mirror'):
        for key, body in data[src]['entries'].items():
            if is_stub(body):
                stub_left.append((key, src))
                continue
            if key not in merged:
                merged[key] = body
                source[key] = src
            elif len(body) > len(merged[key]) and source[key] != 'glm5':
                # 同号两份全文不一致时取更长者，但 glm5 目标文件的版本保持不动
                lines.append('  警告: 同号 %s 在 %s 出现更长全文(%d > %d, 原%s)，已取长版'
                             % (key, src, len(body), len(merged[key]), source[key]))
                merged[key] = body
                source[key] = src
    unresolved = []
    for key, src in stub_left:
        if key not in merged:
            unresolved.append((key, src))
    if unresolved:
        lines.append('  错误: 以下占位找不到任何全文，中止: %s' % unresolved)
        OUT_REPORT.write_text('\n'.join(lines), encoding='utf-8')
        return 1

    keys = sorted(merged.keys())
    out_parts = [data['glm5']['header'], '']
    for key in keys:
        out_parts.append(merged[key])
        out_parts.append('')
    out_text = '\n'.join(out_parts)
    if data['glm5']['bom']:
        out_bytes = b'\xef\xbb\xbf' + out_text.encode('utf-8')
    else:
        out_bytes = out_text.encode('utf-8')
    FILES['glm5'].write_bytes(out_bytes)
    lines.append('[glm5 合并后] 条目=%d 字节=%d(含BOM)' % (len(keys), len(out_bytes)))
    lines.append('  来源统计: ' + str({s: sum(1 for v in source.values() if v == s) for s in ('glm5', 'gpt5', 'mirror')}))

    # ---- gpt5 占位回填 ----
    g = data['gpt5']
    filled = 0
    parts = [g['header'], ''] if g['header'] else []
    for key in g['order']:
        body = g['entries'][key]
        if is_stub(body):
            parts.append(merged[key])
            filled += 1
        else:
            parts.append(body)
        parts.append('')
    g_text = '\n'.join(parts)
    g_bytes = (b'\xef\xbb\xbf' if g['bom'] else b'') + g_text.encode('utf-8')
    FILES['gpt5'].write_bytes(g_bytes)
    lines.append('[gpt5 回填] 占位已补=%d 字节=%d' % (filled, len(g_bytes)))

    # ---- 校验 ----
    checks = {
        'glm5_无占位残留': STUB_MARK not in out_text,
        'gpt5_无占位残留': STUB_MARK not in g_text,
        'gpt5全部条目已并入': all(k in merged for k in g['entries']),
        'mirror全部条目已并入': all(k in merged for k in data['mirror']['entries']),
        'glm5原全文保留': all((k not in merged) or (merged[k] == body)
                              for k, body in data['glm5']['entries'].items() if not is_stub(body)),
    }
    for name, ok in checks.items():
        lines.append('  校验 %s: %s' % (name, 'PASS' if ok else 'FAIL'))
    OUT_REPORT.write_text('\n'.join(lines), encoding='utf-8')
    return 0 if all(checks.values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
