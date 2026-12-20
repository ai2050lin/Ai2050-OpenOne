"""P4502. Exact color endpoint checks at a common flower/fruit decrement."""
from p4501_base import *
import p4501_base as prev01,p4501_mix as mix,p4501_risk as risk1,p4501_cross as cr,p4501_joint as jt
BASE=prev01.BASE.parent/'p4502'
REF02='2dcde478c2c9ce266a5a43f21969b1bfe064ee75d95b565846896909a81b4317'
EX02=['p4501_'+k+'.py' for k in 'base field receiver source cross identity mix joint risk verify complete'.split()]+['p4502_base.py']
def plan02(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False,large=False):
    plan,q,s=plan01(entry,key,title,hyp,method,rule,dict(parent01=REF02,**settings),EX02+list(extra),gpu,large)
    plan['title']=plan['title'].replace('P4501','P4502')
    tag='p4502-'+key
    plan['dataset'].update(id=tag,exposure='Known 85 genera. New contrasts on P4501. No new holdout.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='基线前两名差距、量化和浮点噪声、原有头输出、部位词形与位置、上下文重读、其他非线性。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5','B34/U9998'],boundary='Shared head subtraction, terminal state before B28 and later reading from prefix. Centered ten and eleven group outputs.')
    validate_plan(plan);return plan,q,s
def prior02():
    path=prev01.BASE/'complete.json'
    need(file_sha(path)==REF02,'P4501')
    z=read(path)
    need(file_sha(HERE/'p4501_complete.py')==z['script'] and file_sha(prev01.BASE/'audit.json')==z['core'] and
         file_sha(HERE/'p4501_verify.py')==z['core_script'],'verify')
    prior01()
    for k,v in z['stages'].items():
        d=prev01.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def pins(l):
    return f64(np.load(mix.D/f'pin{l}.npy'))
def delta02(arm):
    return np.hstack([np.load(mix.D/f'd{l}.npy')[mix.idx(arm)-3] for l in HEAD]).astype(float)
def realized(arm):
    return np.hstack([a[:,0]-a[:,mix.idx(arm)] for a in map(pins,HEAD)])
def origins(q):
    a=testrows(q);p=np.arange(N)^4
    return dict(samePosition=sum(len(r['ids'])==len(a[j]['ids']) for r,j in zip(a,p)),
                sameLast=sum(r['ids'][-1]==a[j]['ids'][-1] for r,j in zip(a,p)))
def raw02(mode):
    return np.load(mix.D/'scores.npz')[mode][:,:,:11].astype(float)
def group02(q,x):
    return ratio(flat(x).sum(1),np.full(85,x.size/85),fam(q))
def both02(q,z):
    return dict(card=group02(q,one99(z,0)),profile=group02(q,one99(z,1)))
def sp02(x):return x[np.arange(N)^4]
def segment(x,j,tag):
    y=one99(x,j)
    return {'single':lambda z:z,'part':minus,'species':early.minus_species,'double':dbl}[tag](y)
