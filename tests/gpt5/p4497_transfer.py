"""Recovery of the P4496 arithmetic and layout. Separate precision replicas from new predictions."""
from p4497_base import *
from unittest.mock import patch
import p4497_dense as good,p4497_forecast as failed,p4497_precision as pc
ROOT=BASE/'transfer';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='61e70706e2a39bd029eee49871e19ec9dee61b6afaadc81fb503fd1e80b4d552'
METHODS=['quadratic','second1024','mix','exactCross','exactCurve','hybrid']
CELL=['noW','noV','noAtt','all']
KEYS=['joint']+[method+'_'+k for method in METHODS for k in CELL]+['hOnly','fused']
ARMS=[ft.arm(k,'RAM') for k in KEYS]
def prior():good.prior();checkmod(good,PAR)
def design():
    plan,q,s=plan97(__file__,'transfer','恢复原始逐词片算式，分离门非线性和混合项',
       '保留原批形状与算式后，逐词片选择能在原控制重现，跨分支四格仍可能失败。有限混合项与曲率贡献可区分。',
       '复现 P4496 运算排列，重验选择名单统计，增加同批算术对照。冻结原判据，用已测值仅评分。整体保留第一次失败。',
       'Known P4495 clamps after P4497 dense. Reuse dense benchmark; QK x V only. Restore 27 arms, '
       'P4496 exact formula and slot 8. Score each rule only if uncut relative error <.001 vs '
       'corresponding P4496 V and finite all cells (new hybrid needs exactCross and quadratic pass). '
       'Primary per-token second1024 additionally requires exact layer and frame inclusion counts '
       'vs P4496. Two diagnostics in this layout: change base g*sigmoid to native silu only, then '
       'also compute full products before sparse replace. Compare to prior 19-arm run, no single cause '
       'inferred from layout changes. Exact cross is (S(g+dg)-S(g))*du. Exact curve is '
       '(S(g+dg)-S(g)-Sg*dg)*u; hybrid adds exact cross and quadratic curve to linear. '
       'Score vs quadratic R>.30 and gain>=.10 lower>0 for single and crossed V and native ten '
       'in both forms. Record tail32. Restore parity without changing dose, threshold, K or dataset. '
       'Family 4000 seed4475. CUDA 2700s 72MiB. No actual intervention data used for selection.',
       dict(source_dense=PAR,arms=ARMS,keys=KEYS),['p4497_precision.py','p4497_pool.py','p4497_forecast.py',
             'p4497_dense.py','p4494_verify.py'],True)
    plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5'],layers=list(range(31)))
    validate_plan(plan);return plan,q,s
def gate(t,l,layer,g,u,dg,du,flags,meta):
    s=g.sigmoid();h=g*s
    grad=s*(1+g*(1-s))
    half=.5*s*(1-s)*(2+g*(1-2*s))
    linear=grad*u*dg+h*du
    mix=grad*dg*du
    curve=half*u*dg.square()
    second=mix+curve
    out=linear+second
    act=layer.mlp.act_fn
    out[:,:,0]=act(g[:,:,0]+dg[:,:,0])*(u[:,:,0]+du[:,:,0])-h[:,:,0]*u[:,:,0]
    out[:,:,9:13]=linear[:,:,9:13]+mix[:,:,9:13]
    for start,method in [(13,'exactCross'),(17,'exactCurve'),(21,'hybrid')]:
        for i in range(start,start+4):
            ds=act(g[:,:,0]+dg[:,:,i])-h[:,:,0]
            other=ds*du[:,:,i] if method!='exactCurve' else (ds-grad[:,:,0]*dg[:,:,i])*u[:,:,0]
            out[:,:,i]=linear[:,:,i]+other
            if method=='hybrid':out[:,:,i]+=curve[:,:,i]
    if l not in meta['freq']:
        meta['freq'][l]=t.zeros((2,g.shape[-1]),device='cuda',dtype=t.int32)
        meta['cursor'][l]=0
    frame,valid=meta['groups'][meta['cursor'][l]]
    meta['cursor'][l]+=1
    for i in [5,6,7,8,25,26]:
        ids=second[:,:,i].abs().topk(1024,dim=-1,sorted=False).indices
        if i==8:
            extra=t.as_tensor(valid,device='cuda',dtype=t.int32)[:,:,None].expand_as(ids)
            meta['freq'][l][frame].scatter_add_(0,ids.flatten(),extra.reshape(-1))
        def get(x):return x.gather(2,ids)
        base=h[:,:,0] if i<25 else act(g)[:,:,0]
        z=linear[:,:,i] if i<25 else grad[:,:,0]*u[:,:,0]*dg[:,:,i]+base*du[:,:,i]
        if i==26:
            v=get(act(g[:,:,0]+dg[:,:,i])*(u[:,:,0]+du[:,:,i])-base*u[:,:,0])
        else:
            v=act(get(g[:,:,0])+get(dg[:,:,i]))*(get(u[:,:,0])+get(du[:,:,i]))-get(base)*get(u[:,:,0])
        out[:,:,i]=z.scatter(2,ids,v)
    return out
def run(q,s):
    tags=['joint']+CELL*6+['hOnly','fused']
    need(len(tags)==len(pr.KEYS)==len(KEYS)==27,'layout')
    with patch.multiple(pr,D=D,KEYS=tags,ARMS=ARMS,gate0=gate):
        pr.run(q,s)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    x=np.load(D/'estimate.npy').astype(float)
    prev=np.load(pr.D/'estimate.npy').astype(float)
    prior19=np.load(failed.D/'estimate.npy')[:,15].astype(float)
    counts=np.load(D/'count.npy').astype(int)-np.load(pr.D/'count.npy')
    errors={k:float(rel(x[:,4*(i+1)],prev[:,pr.idx(k)])) for i,k in enumerate(METHODS[:-1])}
    errors['joint']=float(rel(x[:,0],prev[:,0]))
    support={k:v<.001 for k,v in errors.items()}
    support['hybrid']=support['exactCross'] and support['quadratic']
    support['second1024']=support['second1024'] and not np.any(counts)
    controls={k:dict(vsOld=rel(x[:,i],prev[:,pr.idx('second1024')]),vs19=rel(x[:,i],prior19))
              for k,i in [('replica',8),('hOnly',25),('fused',26)]}
    result=dict(replication=errors,counts=int(np.abs(counts).sum()),diagnostics=controls,usable=support)
    tab=[];out=[]
    a,bv,c,co=pc.source();J=ft.fixedJ();f=fam(q)
    quad=fc.interact(a,'weight_value')[1]
    for i,name in enumerate(METHODS):
        if not support[name]:continue
        j=4*i+1
        est=x[:,j+3]-x[:,j]-x[:,j+1]+x[:,j+2]
        res=result[name]={}
        for mode,val in [('V',bv),('native',co['native']),('tail32',co['tail32'])]:
            truth=fc.interact(val,'weight_value')[1]
            y,z=(est,quad) if mode=='V' else (J(est),J(quad))
            r=res[mode]=measure(truth,y,z,f)
            for fr,forms in r.items():
                for metric,v in forms.items():
                    out.append(dict(arm=name,mode=mode,frame=fr,metric=metric,R=v['R'][0],lower=v['R'][1],
                         quad=v['simple'][0],gain=v['gain'][0],low=v['gain'][1],
                         win=bool(v['R'][0]>.30 and v['gain'][0]>=.10 and v['gain'][1]>0)))
    for i,v in enumerate(crosscheck(q)):
        tab.append(dict(case=v['case_id'],**{key:float(np.linalg.norm(x[i,u]-prev[i,pr.idx('second1024')]))
                                            for key,u in [('original',8),('hOnly',25),('fused',26)]}))
    return result,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
