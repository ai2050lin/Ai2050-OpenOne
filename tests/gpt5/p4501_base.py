"""P4501. New receiver counterfactuals and per-layer sources, exposed P4488 panel only."""
from p4500_base import *
import p4500_base as prev00,p4500_replay as rp,p4500_projection as pj,p4500_capture as ac
import p4489_rank as rank89,p4489_span as span89,p4494_reverse as rev94
BASE=prev00.BASE.parent/'p4501'
REF01='6bc6a77770d7322f06eeb702da9867e4dc2d081013f6395539b5ade7f279e731'
EX01=['p4500_'+k+'.py' for k in 'base ledger capture alias projection intervene replay neighbors reachable consensus verify'.split()]+['p4501_base.py']
def plan01(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False,large=False):
    plan,q,s=plan00(entry,key,title,hyp,method,rule,dict(parent00=REF01,**settings),EX01+list(extra),gpu,large)
    plan['title']=plan['title'].replace('P4500','P4501')
    tag='p4501-'+key
    plan['dataset'].update(id=tag,exposure='Exposed 44 families 85 genus pairs 170 plants. No fresh holdout.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='同属混淆、词形、询问部位与末位接收态、两头复用、RMS 增益和分数舍入。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5'],boundary='Natural noun residual, attention and MLP contributions to heads and terminal color response at fixed Dhat')
    validate_plan(plan)
    return plan,q,s
def prior01():
    path=prev00.BASE/'audit.json'
    need(file_sha(path)==REF01,'P4500')
    z=read(path);need(file_sha(HERE/'p4500_verify.py')==z['script'],'check')
    prior00()
    for k,v in z['stages'].items():
        d=prev00.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def real01(mode,arm):
    x=ten(center(np.load(rp.D/'scores.npz')[mode]))
    return x[:,0]-x[:,rp.idx(arm)]
def fixes(q):
    i=np.arange(N);a=rev94.contexts(q)
    need(np.array_equal(a['wording'],(i+680)%N),'wording')
    return dict(own=i,**a,other=i^3,partMate=i^6)
def geom01(q):
    keep,ix,si,t=span89.slots(q)
    n=np.bincount(si)
    need(len(si)==4926 and (si>=DEV//2).sum()==3878,'count')
    return keep,ix,si,t,n
def fit01(q,t,p,ctrl):
    out=stats99(q,t,p,ctrl)
    out['signed']=ratio(dot00(t,p),dot00(t,t),fam(q))
    return out
def read01():
    return np.load(pj.D/'forecast.npz')['res23']
