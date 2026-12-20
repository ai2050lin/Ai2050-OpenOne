"""P4500. Decompose old errors and test single-query forecasts on challenged names."""
from p4499_base import *
import p4499_base as prev99,p4499_chain as chain,p4499_field as cap,p4499_early as early
import p4491_factor as live,p4491_matched as matched,p4494_pool as gallery,p4499_causal as ca
from itertools import permutations
BASE=prev99.BASE.parent/'p4500'
REF00='2ff34fa5409b3d1356ad0d7f04ddecab6d88e5bee223f402be49e4dacf03da31'
EX00=['p4499_'+k+'.py' for k in 'base field route causal scale early chain frame verify'.split()]+['p4500_base.py']
def plan00(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False,large=False):
    plan,q,s=plan99(entry,key,title,hyp,method,rule,dict(parent99=REF00,**settings),EX00+list(extra),gpu,large)
    plan['title']=plan['title'].replace('P4499','P4500')
    tag='p4500-'+key
    plan['dataset'].update(id=tag,exposure='P4499 exposed 85 genus pairs 44 families 2 frames. No novel species.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='名称形式、语境偏移、部位、幅值、数值精度、内容及接收端误差互相抵消。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5'],boundary='Terminal heads 256, actual V replacement, same-family aliases, centered ten scores')
    validate_plan(plan)
    return plan,q,s
def prior00():
    path=prev99.BASE/'audit.json'
    need(file_sha(path)==REF00,'parent')
    z=read(path)
    need(file_sha(HERE/'p4499_verify.py')==z['script'],'check')
    prior99()
    for k,v in z['stages'].items():
        d=prev99.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def j10(x):return ten(x.transpose(0,2,1)).transpose(0,2,1)
def act(J,d):return (J@d[:,:,None])[...,0]
def raw00(q):
    _,j,y,_,d=early.observations(q)
    W=early.weights(q,next(x for tag,x in early.kernels(q) if tag=='hs23'))
    J=j10(j);pJ=(W@J[:680].reshape(680,-1)).reshape(J.shape)
    diag,obs=chain.assemble(q,dict(np.load(chain.D/'keys.npz')))
    pd=obs['head'][1]['main']
    need(np.allclose(act(pJ,pd),obs['color'][1]['main'],atol=1e-9),'J order')
    raw=np.load(live.D/'scores.npz')
    def effect(mode,k):
        a=ten(center(raw[mode]))
        return a[:,live.idx('base')]-a[:,live.idx(k)]
    need(np.allclose(effect('native','v'),y,atol=1.e-9),'F')
    return J,pJ,d,pd,y,effect('tail32','v'),diag
def folds00(q):
    f=np.repeat(fam(q),8)
    for group in np.unique(f):
        tr=np.flatnonzero(f!=group);test=np.flatnonzero(f==group)
        yield tr,np.r_[test,test+680]
def metrics00():
    for j,fr in enumerate(FRAMES):
        for tag,fn in [('question',lambda t:t),('species',early.minus_species),('double',dbl)]:
            yield fr+'_'+tag,lambda t:fn(one99(t,j))
def dot00(a,b):return (flat(a)*flat(b)).sum(1)
def rows00(q,tag,t,pred,keys):
    for g,row in enumerate(names(q)[:340:4]):
        def norm(x):return float(np.linalg.norm(flat(x)[g]))
        yield dict(case=tag+'_'+str(g),genus=row['genus'],family=row['family'],zero=norm(t),
               **{k:norm(t-pred[k]) for k in keys})
