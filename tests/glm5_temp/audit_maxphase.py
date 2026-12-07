"""Read-only probe: highest Phase number across all MEMO files; tail bytes of the GLM5 MEMO."""
import re, os
from pathlib import Path
ROOT = Path('D:/AI2050/Ai2050-OpenOne')
OUT = ROOT / 'tests/glm5_temp/_maxphase.txt'
L = []
best = (0, '', '')
for p in ROOT.glob('research/*/docs/AGI_*MEMO*.md'):
    try:
        text = p.read_bytes().decode('utf-8', errors='ignore')
    except OSError:
        continue
    nums = [int(m.group(1)) for m in re.finditer(r'^#{1,4} Phase[ _-]?(\d+)', text, flags=re.M)]
    if nums:
        last = [(m.group(1), m.group(0)) for m in re.finditer(r'^#{1,4} Phase[ _-]?(\d+).*', text, flags=re.M)][-1]
        L.append(f'{p.relative_to(ROOT)}: headings={len(nums)} max={max(nums)} last_heading={last[1][:90]}')
        if max(nums) > best[0]:
            best = (max(nums), str(p.relative_to(ROOT)), last[1][:90])
    else:
        L.append(f'{p.relative_to(ROOT)}: no phase headings')
L.append(f'\nGLOBAL MAX: {best}')
g = ROOT / 'research/glm5/docs/AGI_GLM5_MEMO.md'
raw = g.read_bytes()
L.append(f'\nGLM5 MEMO bytes={len(raw)} head={raw[:3]!r} tail={raw[-200:]!r}')
for p in (ROOT / 'research/glm5/docs').glob('AGI_GLM5_MEMO*'):
    L.append(f'  {p.name} bytes={p.stat().st_size}')
OUT.write_text('\n'.join(L), encoding='utf-8')
