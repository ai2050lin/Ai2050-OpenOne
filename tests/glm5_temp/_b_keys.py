import io, json
import numpy as np
from pathlib import Path
OUT = Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_strong_unit_community_v1')
rep = []
for n in ('grad-raw.npz', 'scan-raw.npz'):
    with np.load(OUT / n, allow_pickle=False) as z:
        rep.append('%s: %s' % (n, {k: (z[k].shape, str(z[k].dtype)) for k in z.files}))
nom = json.loads((OUT / 'nomination.json').read_text(encoding='utf-8'))
rep.append('nom keys: %s' % list(nom.keys()))
for f in ('0', '1'):
    rep.append('fold %s keys: %s' % (f, list(nom[f].keys())))
    for k, v in nom[f].items():
        if isinstance(v, dict):
            rep.append('  %s -> dict keys %s' % (k, list(v.keys())[:20]))
            for kk, vv in list(v.items())[:3]:
                rep.append('     %s: %s' % (kk, (type(vv).__name__, (len(vv) if hasattr(vv, '__len__') else vv, str(vv)[:160]))))
        else:
            rep.append('  %s: %s' % (k, str(v)[:200]))
for k in nom:
    if k not in ('0', '1'):
        rep.append('%s: %s' % (k, str(nom[k])[:400]))
tech = json.loads((OUT / 'technical.json').read_text(encoding='utf-8'))
rep.append('tech keys: %s' % list(tech.keys()))
rep.append('tech scales: %s' % {k: tech[k] for k in tech if k not in ('per_packet',)})
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b_keys.txt', 'w', encoding='utf-8').write('\n'.join(rep))
print('ok')
