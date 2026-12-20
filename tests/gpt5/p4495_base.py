"""P4495. Causal prefix through name only. Reuse signed plans, exposed records and CUDA guard."""
from p4494_base import *
import p4494_base as prev94,p4494_route as route,p4494_reverse as rev,p4494_contest as cc
BASE=prev94.BASE.parent/'p4495'
REF95='6bfeff036d02246de982a73d7b2f5ccd267b2acf31b425d48250f3ce67fdd5b7'
EX95=['p4494_'+k+'.py' for k in 'base margin contrast matrix reverse pool contest orientation route verify'.split()]+['p4495_base.py']
def plan95(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan94(entry,key,title,hyp,method,rule,dict(parent94=REF95,**settings),EX95+list(extra),gpu)
    plan['title']=plan['title'].replace('P4494','P4495')
    tag='p4495-'+key
    plan['dataset'].update(id=tag,exposure='P4488 exposed 85 matched genera 44 evaluation families, 47 dev genera. No new blind senses.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='正交错位、幅度、局部线性失效、共同读出、量化误差、词形和部位主效应。')
    validate_plan(plan)
    return plan,q,s
def prior95():
    need(file_sha(prev94.BASE/'audit.json')==REF95,'P4494')
    z=read(prev94.BASE/'audit.json')
    need(z['script']==file_sha(HERE/'p4494_verify.py'),'audit')
    prior94()
    for k,v in z['stages'].items():
        d=prev94.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'],'prior '+k)
def deriv(x):
    J=np.load(rev.D/'full.npy')[DEV:].astype(float)
    return ten(applyJ(J,x[:,None])[:,0])
def split0(t,q):
    keep,ix,si,pos=slots(q)
    need(np.array_equal(keep%8,np.tile(np.arange(4),len(keep)//4)),'prepart')
    rows=q['cases']
    n=np.array([len(rows[k]['spans']['N']) for k in keep])
    h=np.array([rows[k]['spans']['N'][0] for k in keep])
    need(all(r['spans']['N']==list(range(i,i+j)) and i+j<=min(r['spans']['P'])
             for r,i,j in zip((rows[k] for k in keep),h,n)),'visible')
    return keep,ix,si,pos,n,h
def panel(q):
    keep,ix,si,pos,n,h=split0(None,q)
    return ix[DEV:]-DEV//2,n[DEV//2:],h[DEV//2:]
def merge(t,q,l,d):
    # d: 680 x 10 x arms x 128. Only terminal natural weights depend on the part.
    ix,n,h=panel(q)
    w,_,v,_,m,_,_=packet(l,q)
    scale=t.tensor(w[DEV:,0]*m[DEV:,:1],device='cuda',dtype=t.float32)
    return (scale[:,:,None,None]*d[t.as_tensor(ix,device='cuda')]).sum(1).cpu().numpy()
def armscore(y,p,d,wrong,f):
    r=fitstat(y,p,d,f)
    r['roll']=fitstat(y,p,wrong,f)
    r['joint']=r['passed'] and r['roll']['passed']
    return r
