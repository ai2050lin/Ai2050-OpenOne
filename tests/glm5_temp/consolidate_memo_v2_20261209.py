# -*- coding: utf-8 -*-
"""合并主线研究记录到 research/glm5/docs/AGI_GLM5_MEMO.md —— v2 无损策略。

三份输入（已从 .bak_consolidate_20261209_0311 恢复到原位，本脚本只读它们并把结果写到目标）：
  glm5   research/glm5/docs/AGI_GLM5_MEMO.md   合并目标
  gpt5   research/gpt5/docs/AGI_GPT5_MEMO.md   现役主线全文
  mirror research/glm5/docs/AGI_GPT5_MEMO.md   镜像（含 17 条独有条目）

规则（v2，无损）：
  1. 「（索引）正文在…」占位块一律丢弃（其全文在合并结果中同号可见）。
  2. 内容完全相同（去空白归一化后一致）的块去重，保留首次出现（来源优先级 glm5>gpt5>mirror）。
  3. 其余块全部保留：同号不同内容（历史撞号/不同版本）相邻共存，不删不改号。
  4. 排序：按 Phase 号升序稳定排序（含 .1 子号），同号按来源优先级顺序。
  5. 保留 glm5 文件头与 BOM。
  6. gpt5 文件的 9 条占位块用合并结果中该号的第一个全文块回填，其余原样。
输出报告：tests/glm5_temp/consolidate_report_v2.txt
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
REPORT = ROOT / 'tests/glm5_temp/consolidate_report_v2.txt'

HEAD = re.compile(r'(?m)^#{1,4} Phase[ _]?(\d+)(\.\d+)?([:：.]?[ \t]?.*)$')
STUB_MARK = '（索引）正文在'


def parse(path: Path):
    raw = path.read_bytes()
    bom = raw.startswith(b'\xef\xbb\xbf')
    text = raw.decode('utf-8-sig').replace('\r\n', '\n')
    ms = list(HEAD.finditer(text))
    header = text[:ms[0].start()].strip('\n') if ms else ''
    blocks = []   # (key, idx, body)
    stubs = []    # (key, body)
    for i, m in enumerate(ms):
        key = (int(m.group(1)), int((m.group(2) or '.0').lstrip('.')))
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        body = text[m.start():end].strip('\n')
        if is_stub(body):
            stubs.append((key, body))
        else:
            blocks.append((key, body))
    return {'bom': bom, 'header': header, 'blocks': blocks, 'stubs': stubs}


def is_stub(body: str) -> bool:
    return STUB_MARK in '\n'.join(body.split('\n')[:6])


def norm(s: str) -> str:
    return re.sub(r'\s+', '', s)


def heading_line(body: str) -> str:
    return body.split('\n')[0]


def main() -> int:
    data = {k: parse(v) for k, v in FILES.items()}
    lines = []
    for k, d in data.items():
        lines.append('[%s] 全文块=%d 占位=%d' % (k, len(d['blocks']), len(d['stubs'])))

    # ---- 收集（glm5 > gpt5 > mirror 优先级顺序收集，保持稳定排序输入序）----
    collected = []            # (key, src, body)
    seen_norm = {}            # norm -> True
    dedup_identical = 0
    for src in ('glm5', 'gpt5', 'mirror'):
        for key, body in data[src]['blocks']:
            n = norm(body)
            if n in seen_norm:
                dedup_identical += 1
                continue
            seen_norm[n] = True
            collected.append((key, src, body))

    # 同号占位必须有全文可用
    by_key = {}
    for key, _, body in collected:
        by_key.setdefault(key, []).append(body)
    unresolved = [(k, b) for k, b in (data['glm5']['stubs'] + data['gpt5']['stubs'] + data['mirror']['stubs'])
                  if k not in by_key]
    if unresolved:
        lines.append('错误: 以下占位号没有任何全文块: %s' % sorted({k for k, _ in unresolved}))
        REPORT.write_text('\n'.join(lines), encoding='utf-8')
        return 1

    # ---- 排序并写出 glm5 memo ----
    collected.sort(key=lambda x: x[0])   # 稳定：同号保持收集顺序
    parts = [data['glm5']['header'], '']
    for key, src, body in collected:
        parts.append(body)
        parts.append('')
    out_text = '\n'.join(parts)
    out_bytes = (b'\xef\xbb\xbf' if data['glm5']['bom'] else b'') + out_text.encode('utf-8')
    FILES['glm5'].write_bytes(out_bytes)
    lines.append('[glm5 合并后] 块=%d 去掉同文重复=%d 字节=%d(含BOM)'
                 % (len(collected), dedup_identical, len(out_bytes)))

    # 同号多块（共存的历史撞号/版本）清单
    multi = {k: v for k, v in sorted(by_key.items()) if len(v) > 1}
    lines.append('  同号多块共存 %d 个号:' % len(multi))
    for k, bodies in multi.items():
        key_str = '%d.%d' % k if k[1] else str(k[0])
        lines.append('    %s: %s' % (key_str,
                                     ' | '.join(heading_line(b)[:48] for b in bodies)))

    # ---- gpt5 占位回填（其余原样）----
    g = data['gpt5']
    parts = ([g['header'], ''] if g['header'] else [])
    filled = []
    for key, body in g['stubs']:
        parts.append(by_key[key][0])
        parts.append('')
        filled.append(key)
    # 原全文块按原顺序放回：直接扫描备份原文，按出现顺序输出（占位替换为全文）
    raw_text = (ROOT / 'research/gpt5/docs/AGI_GPT5_MEMO.md.bak_consolidate_20261209_0311').read_bytes().decode('utf-8-sig').replace('\r\n', '\n')
    ms = list(HEAD.finditer(raw_text))
    parts = ([g['header'], ''] if g['header'] else [])
    for i, m in enumerate(ms):
        key = (int(m.group(1)), int((m.group(2) or '.0').lstrip('.')))
        end = ms[i + 1].start() if i + 1 < len(ms) else len(raw_text)
        body = raw_text[m.start():end].strip('\n')
        parts.append(by_key[key][0] if is_stub(body) else body)
        parts.append('')
    g_text = '\n'.join(parts)
    g_bytes = (b'\xef\xbb\xbf' if g['bom'] else b'') + g_text.encode('utf-8')
    FILES['gpt5'].write_bytes(g_bytes)
    lines.append('[gpt5 回填] 占位补全=%d 个号: %s' % (len(filled), [str(k[0]) for k in filled]))

    # ---- 校验 ----
    merged_norms = {norm(b) for _, _, b in collected}
    checks = {
        'glm5_无占位残留': STUB_MARK not in out_text,
        'gpt5_无占位残留': STUB_MARK not in g_text,
        'glm5全文块全部并入': all(norm(b) in merged_norms for _, b in data['glm5']['blocks']),
        'gpt5全文块全部并入': all(norm(b) in merged_norms for _, b in data['gpt5']['blocks']),
        'mirror全文块全部并入': all(norm(b) in merged_norms for _, b in data['mirror']['blocks']),
    }
    for name, ok in checks.items():
        lines.append('  校验 %s: %s' % (name, 'PASS' if ok else 'FAIL'))
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    return 0 if all(checks.values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
