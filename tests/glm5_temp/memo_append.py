"""Append one audit Phase entry to the tail of research/glm5/docs/AGI_GLM5_MEMO.md (append-only, bytes mode).
Phase number = max over all MEMO files + 1, computed at write time."""
import re, sys
from datetime import datetime
from pathlib import Path

ROOT = Path('D:/AI2050/Ai2050-OpenOne')
OUT = ROOT / 'tests/glm5_temp/_memo_append.txt'
BODY = ROOT / 'tests/glm5_temp/_memo_body.md'
TARGET = ROOT / 'research/glm5/docs/AGI_GLM5_MEMO.md'

best = 0
for p in ROOT.glob('research/*/docs/AGI_*MEMO*.md'):
    try:
        text = p.read_bytes().decode('utf-8', errors='ignore')
    except OSError:
        continue
    for m in re.finditer(r'^#{1,4} Phase[ _-]?(\d+)', text, flags=re.M):
        best = max(best, int(m.group(1)))
n = best + 1
ts = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')
body = BODY.read_text(encoding='utf-8').replace('{N}', str(n)).replace('{TS}', ts)
raw = TARGET.read_bytes()
before = len(raw)
sep = b'' if raw.endswith(b'\n\n') else (b'\n' if raw.endswith(b'\n') else b'\n\n')
data = sep + body.replace('\r\n', '\n').encode('utf-8')
with open(TARGET, 'ab') as f:
    f.write(data)
    f.flush()
after = TARGET.read_bytes()
head = after[:3]
ok_head = head == b'\xef\xbb\xbf'
old_prefix_intact = after[:before] == raw
tail_text = after[-400:].decode('utf-8', errors='replace')
OUT.write_text('\n'.join([
    f'phase={n} ts={ts} max_before={best}',
    f'bytes_before={before} bytes_after={len(after)} appended={len(data)}',
    f'bom_preserved={ok_head} old_content_prefix_intact={old_prefix_intact}',
    f'tail_headings={re.findall(r"^## Phase .*$", after.decode("utf-8", errors="ignore"), flags=re.M)[-2:]}',
    '--- tail ---', tail_text]), encoding='utf-8')
sys.exit(0 if (ok_head and old_prefix_intact and len(after) == before + len(sep) + len(data)) else 3)
