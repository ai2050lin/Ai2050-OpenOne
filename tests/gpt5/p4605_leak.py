"""Split protection damage by destination colour in absolute question order."""
from pathlib import Path
import json,numpy as np
u=Path(__file__).resolve().parent/'result/p4605'
z=np.array(json.loads((u/'panel.json').read_text('utf8'))['colors'])
assert set(z)=={1,7}
s=np.load(u/'replay3/local/scores.npz')
info=json.loads((u/'report.json').read_text('utf8'))
split={}
for k in info:
    m=[]
    for j in (0,1):
        keep=[a for a in range(16)if a not in [6*j,6*j+1,6*j+3,6*j+4,12+j*2,13+j*2]]
        out=s[k+'_'+str(j)][:32].argmax(-1)[:,keep]
        orig=s['none0'].argmax(-1)[:,keep]
        bad=out!=orig
        m.append(np.stack([bad.sum(1),(bad&(out==z[:,None])).sum(1),(bad&(out==(8-z[:,None]))).sum(1)],1))
    counts=np.stack(m)
    totals=counts.sum((0,1))
    assert totals[0]==round(info[k]['all']['damage']*640)
    split[k]=dict(total=totals.tolist(),bySideAndPair=counts.tolist())
(u/'leak.json').write_text(json.dumps(split),encoding='utf8')
print(split['joint8']['total'])
