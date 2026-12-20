"""Does the single region preserve top choices at both endpoints, especially among known failures?"""
from p4504_base import *
import p4504_suffix as sx,p4504_routes as rt,p4504_fixed as ds,p4504_identity as ia
ROOT=BASE/'endpoint';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='d1c8ad627dc9daea8782c3cf8bab75ac174c15f19bc9fa69ca7bd6a1c8bdc127'
SUB='4f9c1d95d7cbdef7bcdf4fe7b0e3cd1922258463633f4a93a12bf3a3579edf01'
def prior():prior04();checkmod(sx,PAR);checkmod(ia,SUB);checkmod(ds,sx.PAR);checkmod(rt,sx.SUB)
def design():
    return plan04(__file__,'endpoint','物名之前和其后分别交换，能否复现两端首位和同色近邻反应',
        '连续分数足够接近时，单独换名称段或后继段仍可能错过关键变色，尤其原分歧题。',
        '按原先是否花色基线稳定、两名称、曾有 54 与 26 题分歧分别记。核对未施加和施加固定信号的首位。留存两端和 9998 观察量。',
        'Exposed. Zero endpoint disagreements vs replacing entire prefix on all 1360 rows before and after '
        'the B25 mean, both precision settings and both head doses. Among changes count exact donor matches, '
        'and count induced extra changes. Split 21 stable genera and previous 54/26 stress sets, no new '
        'test of protection. Require zero ties for lossless interpretation. CPU900s 72MiB.',
        dict(parent=PAR,identity=SUB),['p4504_'+k+'.py' for k in ['engine','bank','risk','routes','dose','fixed','identity','suffix']])
def run(q,s):save99(D,q,PAR)
def panels():
    u=f64(np.load(sx.D/'unit.npy'))
    for mode in ['native','tail32']:
        a=np.load(sx.D/'scores.npz')[mode][:,:,:11].astype(float)
        for j,k in enumerate(['direct','shared']):
            def get(v):return dict(zip(['self','N','S','C'],[sx.cube(v,j)[i] for i in [0,2,4,6]]))
            for i,label in enumerate(['before','after']):
                yield '_'.join([mode,k,label]),get(a[:,i::2]),get(u[:,i::2])
def summary(x,ties,mask):
    a=x['self'];c=x['C'];change=(a!=c)&mask
    info=dict(n=int(mask.sum()),changed=int(change.sum()),ties=int((mask&ties).sum()))
    for name in ['N','S']:
        y=x[name];ok=y==c
        info[name]=dict(covered=int((ok&change).sum()),miss=int((~ok&change).sum()),
                         extra=int((~ok&mask&~change).sum()),bad=int((~ok&mask).sum()))
    return info
def score(q,s,first):
    f,g=risk04();ok=jt.rowsets(q)[np.arange(N)%680//8];rep={};out=[];tab=[]
    masks=dict(all=np.ones(N,bool),known=ok,bad54=f,repeat26=g)
    colors=q['design']['colors']
    for block,v,u in panels():
        x={k:z.argmax(-1) for k,z in v.items()}
        ties=np.logical_or.reduce([(z==z.max(-1,keepdims=True)).sum(-1)>1 for z in v.values()])
        r=rep[block]={}
        for name,mask in masks.items():
            z=r[name]=summary(x,ties,mask)
            for k in ['N','S']:
                out.append(dict(target=block,subset=name,arm=k,n=z['n'],changed=z['changed'],ties=z['ties'],**z[k]))
        for i,row in enumerate(testrows(q)):
            item=dict(case=block+'_'+row['case_id'],noun=row['noun'],known=bool(ok[i]),bad54=bool(f[i]),repeat26=bool(g[i]),tie=bool(ties[i]))
            for k in x:
                item[k]=colors[x[k][i]];item[k+'_yellowGreen']=float(v[k][i,10]-v[k][i,4])
                # Only the original BF16 pre-down-projection activation is available.
                item[k+'_U9998native']=float(u[k][i])
            tab.append(item)
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
