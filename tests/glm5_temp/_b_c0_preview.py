"""Zero-GPU preview of the invariance profile (C0) from the archived B-step data: pool overlap by object and by colour."""
import io
import json
from pathlib import Path

import numpy as np

OUT=Path(r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_strong_unit_community_v1')
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
LAYERS=list(range(27,40))
KS=(175,871,1358)
with np.load(OUT/'grad-raw.npz',allow_pickle=False) as z:
    pool=z['pool'];A=z['A'].astype(np.float32);ids=z['case_ids'].tolist()
with np.load(OUT/'scan-raw.npz',allow_pickle=False) as z:
    S=z['scores'][0].astype(np.float32)
rows=[json.loads(x) for x in io.open(OUT/'case_results.jsonl',encoding='utf-8').read().splitlines() if x.strip()]
assert [r['case_id'] for r in rows]==ids
fam=np.array([r['family_id'] for r in rows]);frame=np.array([r['frame'] for r in rows]);win=S.argmax(1)
C=len(rows);ar=np.arange(C)
same_obj=np.zeros((C,C),bool)
for f in set(fam.tolist()):
    m=np.flatnonzero(fam==f);same_obj[np.ix_(m,m)]=True
np.fill_diagonal(same_obj,False)
same_col=(win[:,None]==win[None,:])&~same_obj
diff=~same_obj&~same_col
def sets(li,k):
    p=pool[:,li,:];a=A[:,li,:]
    if k==pool.shape[2]:
        return p
    keep=np.argsort(-a,axis=1,kind='stable')[:,:k]
    return np.take_along_axis(p,keep,1)
def overlap(X):
    M=np.zeros((C,NEURONS:=17408),np.float32);M[np.repeat(ar,X.shape[1]),X.ravel()]=1.
    O=(M@M.T)/X.shape[1]
    return O
report={};table=['|层|k|同物体两问法|不同物体|同色不同物体|异色不同物体|同物体/不同物体|同色/异色|','|---|---|---|---|---|---|---|---|']
for li,b in enumerate(LAYERS):
    report[str(b)]={}
    for k in KS:
        O=overlap(sets(li,k))
        so=float(O[same_obj].mean());do=float(O[diff|same_col].mean());sc=float(O[same_col].mean());dc=float(O[diff].mean())
        report[str(b)][str(k)]=dict(same_object=round(so,4),different_object=round(do,4),same_colour=round(sc,4),different_colour=round(dc,4),
            ratio_object=round(so/do,3) if do>0 else None,ratio_colour=round(sc/dc,3) if dc>0 else None)
        table.append(f"|B{b}|{k}|{so:.4f}|{do:.4f}|{sc:.4f}|{dc:.4f}|{so/do:.2f}|{sc/dc:.2f}|" if dc>0 else f"|B{b}|{k}|{so:.4f}|{do:.4f}|{sc:.4f}|0|{so/do:.2f}|—|")
io.open(OUT/'invariance-preview.json','w',encoding='utf-8').write(json.dumps(dict(note='C0 preview, descriptive only, no threshold',layers=LAYERS,k=list(KS),report=report),ensure_ascii=False,indent=1))
io.open(OUT/'invariance-preview.md','w',encoding='utf-8').write('# 不变性剖面预览（零 GPU，描述性，无阈值）\n\n候选池重合率 = 两题最强单元集合的交除以 k。\n\n'+'\n'.join(table)+'\n')
json.dump(dict(ok=True,rows=C),open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_c0_preview_done.txt','w'))
