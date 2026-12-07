import json
from pathlib import Path
import numpy as np
OUT=Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_unit_parameter_swap_v1')
names=json.loads((OUT/'arm-names.json').read_text(encoding='utf-8-sig'))
nom=json.loads((OUT/'b-nomination.json').read_text(encoding='utf-8-sig'))
qs=[json.loads(l) for l in (OUT/'questions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
spec=json.loads((OUT/'protocol.json').read_text(encoding='utf-8-sig'))['analysis']['selection']
with np.load(OUT/'scan-raw.npz') as z:raw={k:z[k] for k in z.files}
with np.load(OUT/'record-raw.npz') as z:rec={k:z[k] for k in z.files}
with np.load(OUT/'donor-means.npz') as z:d={k:z[k] for k in z.files}
S=raw['scores'].transpose(1,0,2).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0)
C,A=S.shape[:2];idx=lambda nm:names.index(nm)
base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[np.arange(C),win]=-np.inf;riv=tmp.argmax(1)
cls=rec['classes'].astype(np.int64)
out=[]
out.append(f'classes dtype {rec["classes"].dtype} shape {rec["classes"].shape}; win==cls0 {np.mean(win==cls[:,0]):.4f}; riv==cls1 {np.mean(riv==cls[:,1]):.4f}')
out.append(f'base top==win colour: {np.mean(TOP[:,0]==win):.4f}  (TOP stores token id, not colour index) dtype {TOP.dtype}')
out.append(f'first 5 TOP base {TOP[:5,0].tolist()} classes {cls[:5].tolist()}')
# TOP is the token id; map to colour index via choices
ch=spec['choices'];tok2col={}
for ci,ids in enumerate(ch):
    for t in ids:tok2col[t]=ci
col_of=np.vectorize(lambda t:tok2col.get(int(t),-1))
TC=col_of(TOP)
out.append(f'base colour-index agreement with win: {np.mean(TC[:,0]==win):.4f}')
half=[spec['halves'][q['family_id']] for q in qs];fold=np.array([0 if nom['0']['held_out']==h else 1 for h in half])
def pick(T,c,x,tag):return np.where(fold==0,T[:,idx(f'sw:{c}:{x}:{tag}:0')],T[:,idx(f'sw:{c}:{x}:{tag}:1')])
for x,tag in ((39,'full'),(34,'full'),(34,'gp'),(27,'gp')):
    for c in ('own','rival','third','mixed'):
        T=pick(TC,c,x,tag)
        out.append(f'B{x} {tag} {c}: top==own {np.mean(T==win):.3f} ==rival {np.mean(T==riv):.3f} ==third {np.mean(T==cls[:,2]):.3f} noncolour {np.mean(T<0):.3f}')
out.append('donor mean norms per class (B39): '+str([round(float(np.linalg.norm(d['means'][12,c,0])),2) for c in range(12)]))
out.append('counts '+str(d['counts'].tolist()))
Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b2_debug.txt').write_text('\n'.join(out),encoding='utf-8')
