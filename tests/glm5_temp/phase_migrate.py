"""One-off: move this agent's two audit entries out of the pointer index file into the canonical MEMO.

AGI_GLM5_MEMO.md is now a pointer index (records migrated to research/gpt5/docs/AGI_GPT5_MEMO.md).
My two entries collided with other sessions (3599, 3649). Move them under reserved numbers
3650 / 3651, leave pointer lines behind, and write index stubs into the mirror file.
All writes verified by disk readback. No other content is touched.
"""
import re, sys, time, json
from pathlib import Path

ROOT = Path('D:/AI2050/Ai2050-OpenOne')
IDX = ROOT / 'research/glm5/docs/AGI_GLM5_MEMO.md'
CANON = ROOT / 'research/gpt5/docs/AGI_GPT5_MEMO.md'
MIRROR = ROOT / 'research/glm5/docs/AGI_GPT5_MEMO.md'
OUT = ROOT / 'tests/glm5_temp/_phase_migrate.txt'
MOVES = [  # (old number, new number, title, original timestamp)
    (3599, 3650, '参考公开直播式研究项目（pequalnp）的集群参与层 fleet.v1 进展评估（审计）', '2026-11-29 07:05'),
    (3649, 3651, '参考集群改进的完成情况复核、整体进展评估与下一步计划（审计）', '2026-11-30 07:08'),
]
report = []

raw = IDX.read_bytes()
head = raw[:3]
text = raw.decode('utf-8')
# first pass: locate both sections on the untouched text
spans = []
for old, new, title, ts in MOVES:
    m = re.search(r'^## Phase %d: (.*?) \[(\d{4}-\d\d-\d\d \d\d:\d\d)\]\n' % old, text, flags=re.M)
    if not m:
        sys.exit('old heading %d not found' % old)
    start = m.start()
    nxt = re.search(r'^## Phase \d+', text[m.end():], flags=re.M)
    end = m.end() + nxt.start() if nxt else len(text)
    spans.append((start, end, text[m.end():end].strip('\n')))
new_text = text
for (old, new, title, ts), (start, end, body) in zip(reversed(MOVES), reversed(spans)):
    pointer = ('<a id="phase-%d-audit"></a> [研究记录已迁至 GPT5 Phase %d](../../gpt5/docs/AGI_GPT5_MEMO.md#record-%d)'
               % (old, new, new))
    new_text = new_text[:start] + pointer + new_text[end:]
for (old, new, title, ts), (start, end, body) in zip(MOVES, spans):
    # the moved record keeps its original timestamp and says why the number changed
    record = ('\n## Phase %d: %s [%s]\n\n> 改号说明：本条原编号 %d，与另一会话的同号记录内容不同；'
              '2026-11-30 按统一编号迁入本文件，原时间戳保留。\n\n%s\n'
              % (new, title, ts, old, body))
    canon_raw = CANON.read_bytes()
    sep = b'' if canon_raw.endswith(b'\n\n') else (b'\n' if canon_raw.endswith(b'\n') else b'\n\n')
    with open(CANON, 'ab') as f:
        f.write(sep + record.encode('utf-8'))
    canon_after = CANON.read_bytes()
    if canon_after[:len(canon_raw)] != canon_raw or canon_after[:3] != canon_raw[:3]:
        sys.exit('canonical file prefix damaged')
    report.append('canon: appended %d bytes for Phase %d (old %d); size %d -> %d'
                  % (len(record.encode('utf-8')), new, old, len(canon_raw), len(canon_after)))
    pointer = ('<a id="phase-%d-audit"></a> [研究记录已迁至 GPT5 Phase %d](../../gpt5/docs/AGI_GPT5_MEMO.md#record-%d)'
               % (old, new, new))
    new_text = new_text[:start] + pointer + new_text[end:]
    # mirror stub
    mirror_raw = MIRROR.read_bytes()
    stub = ('\n## Phase %d: %s [%s]\n\n（索引）正文在 `%s`。\n'
            % (new, title, ts, 'research/gpt5/docs/AGI_GPT5_MEMO.md')).encode('utf-8')
    msep = b'' if mirror_raw.endswith(b'\n\n') else (b'\n' if mirror_raw.endswith(b'\n') else b'\n\n')
    with open(MIRROR, 'ab') as f:
        f.write(msep + stub)
    mirror_after = MIRROR.read_bytes()
    if mirror_after[:len(mirror_raw)] != mirror_raw:
        sys.exit('mirror file prefix damaged')
    report.append('mirror: stub for Phase %d; size %d -> %d' % (new, len(mirror_raw), len(mirror_after)))

# write the index file last: only the two sections were replaced by pointer lines
if head == b'\xef\xbb\xbf' and new_text.startswith('\ufeff'):
    pass
data = new_text.encode('utf-8')
tmp = IDX.with_suffix('.md.tmp_phase')
with open(tmp, 'wb') as f:
    f.write(data)
after = tmp.read_bytes()
removed = 0
for old, new, title, ts in MOVES:
    if ('## Phase %d:' % old).encode() in after or ('## Phase %d:' % new).encode() in after:
        sys.exit('index file still contains a heading for %d' % old)
    removed += 1
tmp.replace(IDX)
final = IDX.read_bytes()
report.append('index: size %d -> %d, head_preserved=%s, pointers_present=%s'
              % (len(raw), len(final), final[:3] == head,
                 all(('Phase %d](../../gpt5/docs/AGI_GPT5_MEMO.md#record-%d)' % (n, n)).encode() in final for _, n, _, _ in MOVES)))
OUT.write_text('\n'.join(report), encoding='utf-8')
print('\n'.join(report))
