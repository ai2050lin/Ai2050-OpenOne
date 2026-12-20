"""P4496. Use P4495's original experiments only as external scoring targets."""
from p4495_base import *
import p4495_base as prev95,p4495_trace as tr95,p4495_stream as st,p4495_paths as pp,p4495_factor as fc,p4495_dose as ds
BASE=prev95.BASE.parent/'p4496'
REF96='34953d9af8488dc9f4e072dd27eaa5ea591086258b59bc9c63ac9232f2c2e17f'
EX96=['p4495_'+k+'.py' for k in 'base trace stream clamp paths factor dose verify'.split()]+['p4496_base.py']
def plan96(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan95(entry,key,title,hyp,method,rule,dict(parent95=REF96,**settings),EX96+list(extra),gpu)
    plan['title']=plan['title'].replace('P4495','P4496')
    tag='p4496-'+key
    plan['dataset'].update(id=tag,exposure='P4495 known paired species and outcomes. 85 genera, 44 families, 2 frames. No new blind data.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='舍入、剂量、单纯增益、错位、词形、归一化、门乘积和注意力的替代解释。')
    validate_plan(plan)
    return plan,q,s
def prior96():
    need(file_sha(prev95.BASE/'audit.json')==REF96,'P4495')
    z=read(prev95.BASE/'audit.json')
    need(z['script']==file_sha(HERE/'p4495_verify.py'),'audit')
    prior95()
    for k,v in z['stages'].items():
        d=prev95.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'],'prior '+k)
def names(q):
    keep,ix,si,pos,n,h=split0(None,q)
    need(np.array_equal(keep[DEV//2:]-DEV,np.arange(N).reshape(-1,8)[:,:4].ravel()),'order')
    return [q['cases'][i] for i in keep[DEV//2:]]
def contrast(x):return {'single':x,'interaction':cross(x)}
def fcast(y,p,c,f):return {k:fitstat(v,contrast(p)[k],contrast(c)[k],f) for k,v in contrast(y).items()}
def measure(y,p,c,f):
    return {key:fcast(y[rowslice(i)],p[rowslice(i)],c[rowslice(i)],f) for i,key in enumerate(FRAMES)}
def ok(r):return all(v['passed'] for a in r.values() for v in a.values())
def hard(x):
    z=x.copy()
    for i,l in enumerate(HEAD):
        u=slice(128*i,128*i+128)
        h=np.load(cc.D/f'H{l}.npy')
        z[:,u]=route.bf(h+z[:,u])-h
    return z
