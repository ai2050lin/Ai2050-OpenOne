"""Post-hoc descriptive extras for B2 (zero GPU, no thresholds, not part of the verdict)."""
import json
from pathlib import Path
import sys

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(REPO/'tests/gpt5'),str(REPO/'tests/glm5'),str(REPO)]
import unaided_colour_unit_parameter_swap as m

OUT=m.OUT
REPORT=REPO/'tests/glm5_temp/_b2_extras.txt'
con=m.read(OUT/'conclusion.json');coh=m.read(OUT/'coherence.json');names=m.read(OUT/'arm-names.json');nom=m.read(OUT/'b-nomination.json')
qs=m.lines(OUT/'questions.jsonl');spec=m.read(OUT/'protocol.json')['analysis']['selection']
with np.load(OUT/'scan-raw.npz',allow_pickle=False) as z:
    raw={k:z[k] for k in z.files}
with np.load(OUT/'record-raw.npz',allow_pickle=False) as z:
    rec={k:z[k] for k in z.files}
S=raw['scores'].transpose(1,0,2).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0);KL=raw['kl'].transpose(1,0)
C,A=KL.shape;ar=np.arange(C);idx=lambda nm:names.index(nm)
base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1);Mb=base[ar,win]-base[ar,rival]
Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0];DM=Ma-Mb[:,None]
cids=np.array(sorted(set(sum(spec['choices'],[]))));CW=np.isin(TOP,cids).astype(float)
half=[spec['halves'][q['family_id']] for q in qs];fold=np.array([0 if nom['0']['held_out']==h else 1 for h in half])
classes=rec['classes'].astype(np.int64);nomh=np.array([m.HALF[nom[str(f)]['nominated_on']] for f in fold]);cnt=rec['counts']
pick=lambda X,c,x,tag:np.where(fold==0,X[:,idx(m.arm_name(c,x,tag,'0'))],X[:,idx(m.arm_name(c,x,tag,'1'))])
colors=spec['colors'];high=spec['high'];low=spec['low']
L=[]
L.append('# 1 donor counts per nomination half (rows by baseline winner colour)')
L.append('|colour|half A|half B|');L.append('|---|---|---|')
for j,c in enumerate(colors):L.append(f'|{c}|{int(cnt[j,0])}|{int(cnt[j,1])}|')
L.append(f'mixed rows: A {int(cnt[:11,0].sum())} / B {int(cnt[:11,1].sum())}')
L.append('')
L.append('# 2 own-donor damage (representativeness of class-mean profiles): median |dM| own vs rival vs third vs mixed, held-out rows')
L.append('|layer|target|own|rival|third|mixed|rival KL|third KL|rival colour rate|third colour rate|');L.append('|---|---|---|---|---|---|---|---|---|---|')
for x in m.F_LAYERS:
    for tag in (('gp','gm','g5','al','full') if x in m.U_LAYERS else ('full',)):
        row=[f'|B{x}|{tag}']
        for c in m.COND4:
            if m.arm_name(c,x,tag,'0') in names:row.append(f'{np.median(np.abs(pick(DM,c,x,tag))):.3f}')
            else:row.append('—')
        if m.arm_name('rival',x,tag,'0') in names:
            row+=[f'{np.median(pick(KL,"rival",x,tag)):.3f}',f'{np.median(pick(KL,"third",x,tag)):.3f}',f'{pick(CW,"rival",x,tag).mean():.3f}',f'{pick(CW,"third",x,tag).mean():.3f}']
        else:row+=['—']*4
        L.append(''.join(row))
L.append('')
L.append('# 3 D1 by winner-colour dependence class (object-level mean of D1; groups only)')
L.append('|layer|group|high-dependence colours (brown gray orange) n|D1|low-dependence colours (green white yellow black) n|D1|');L.append('|---|---|---|---|---|---|')
hmask=np.isin(win,[colors.index(c) for c in high]);lmask=np.isin(win,[colors.index(c) for c in low])
for x in m.U_LAYERS:
    for g in m.GTYPES:
        riv=classes[:,1];ok=(cnt[riv,nomh]>=m.MIN_DONOR)&(cnt[classes[:,2],nomh]>=m.MIN_DONOR)
        TCX=m.colour_index(TOP,spec['choices'])
        D1=(pick(TCX,'rival',x,g)==riv).astype(float)-(pick(TCX,'third',x,g)==riv).astype(float)
        row=[f'|B{x}|{g}']
        for mk in (hmask,lmask):
            mm=mk&ok;row+=['|' + (f'{int(mm.sum())}|{D1[mm].mean():.3f}' if mm.sum() else '0|—')]
        L.append(''.join(row)+'|')
L.append('')
L.append('# 4 key / value coherence (z in null-sd multiples after removing the pool direction; raw cosine in brackets)')
L.append('|layer|gp keys|gp values|gm keys|gm values|g5 keys|g5 values|matched keys (max of 18)|matched values (max)|always keys|always values|');L.append('|---|---|---|---|---|---|---|---|---|---|---|')
for x in m.F_LAYERS:
    if x not in m.U_LAYERS:continue
    k=coh['layers'][str(x)];row=[f'|B{x}']
    for g in m.GTYPES:row+=[f"{k['keys']['sets']['0:'+g]['z']} ({k['keys']['sets']['0:'+g]['raw']:.3f})",f"{k['values']['sets']['0:'+g]['z']} ({k['values']['sets']['0:'+g]['raw']:.3f})"]
    mk=max(k['keys']['sets'][f'{f}:{g}{d}']['z'] for f in ('0','1') for g in m.GTYPES for d in range(3));mv=max(k['values']['sets'][f'{f}:{g}{d}']['z'] for f in ('0','1') for g in m.GTYPES for d in range(3))
    row+=[str(mk),str(mv),str(k['keys']['sets']['0:al']['z']),str(k['values']['sets']['0:al']['z'])]
    L.append('|'.join(row)+'|')
L.append('null sizes: '+json.dumps(coh['layers']['27']['keys']['null']))
L.append('')
L.append('# 5 write-side agreement (predicted colour of net write vs baseline winner), by layer')
L.append('|layer|gp|gm|g5|always|full MLP write|');L.append('|---|---|---|---|---|---|')
w=con['write']
for x in m.F_LAYERS:
    if x in m.U_LAYERS:L.append(f"|B{x}|{con['groups'][f'B{x}:gp']['W']['agree']}|{con['groups'][f'B{x}:gm']['W']['agree']}|{con['groups'][f'B{x}:g5']['W']['agree']}|{w[f'B{x}:0:al']['agree']}/{w[f'B{x}:1:al']['agree']}|{w[f'B{x}:full']['agree']}|")
    else:L.append(f"|B{x}|—|—|—|—|{w[f'B{x}:full']['agree']}|")
L.append('')
L.append('# 6 verdict and passes')
v=con['verdict'];L.append(json.dumps(m.J(v),ensure_ascii=False))
L.append('T-W pass: '+', '.join(k for k,g in con['groups'].items() if g['T-W'])+' ; T-S pass: '+', '.join(k for k,g in con['groups'].items() if g['T-S'])+' ; T-SM pass: '+', '.join(k for k,g in con['groups'].items() if g['T-SM']))
L.append('always pass: '+', '.join(k for k,g in con['always'].items() if g['pass'])+' ; full pass: '+', '.join(k for k,g in con['full'].items() if g['pass']))
L.append('pos: '+json.dumps(m.J(con['positive_control']),ensure_ascii=False)[:1500])
Path(REPO/'tests/gpt5/result/unaided_colour_unit_parameter_swap_v1/posthoc-extras.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
REPORT.write_text('\n'.join(L[:8]+L[16+2*(len(m.U_LAYERS)*5+2):])[:6000]+'\n...\n'+'\n'.join(L[-8:]),encoding='utf-8')
print('ok',len(L))
