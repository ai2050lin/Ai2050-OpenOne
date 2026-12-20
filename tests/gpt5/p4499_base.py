"""P4499. Same exposed NP plant questions, strict readback of P4498."""
from p4498_base import *
import p4498_base as prev98,p4498_token as tk,p4498_read as rd,p4498_aligned as ag,p4498_split as sp
import p4488_single as orig,p4488_predict as pre
from scipy.special import logsumexp,expit,logit
BASE=prev98.BASE.parent/'p4499'
REF99='6f8285455aa5756a06b49af52cb9594c608ae5824a765b767ded4be7209fa32f'
EX99=['p4498_'+k+'.py' for k in 'base signed dose retrieval collisions bridge aligned token read split verify complete'.split()]+['p4499_base.py','p4494_verify.py']
def plan99(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False,large=False):
    plan,q,s=plan98(entry,key,title,hyp,method,rule,dict(parent98=REF99,**settings),EX99+list(extra),gpu,large)
    plan['title']=plan['title'].replace('P4498','P4499')
    tag='p4499-'+key
    plan['dataset'].update(id=tag,exposure='Exposed 85 same flower pairs, 44 families, 2 forms, 2 names, 2 parts. Not a new holdout.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='词形、同属同色、位置旋转、非名称竞争、末段导数随题变、投影幅度及数值精度。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5'],boundary='Last visible query, name and non-name keys and mass, two-head D, terminal V replacement color')
    validate_plan(plan)
    return plan,q,s
def prior99():
    path=prev98.BASE/'complete.json'
    need(file_sha(path)==REF99,'parent')
    z=read(path)
    need(file_sha(prev98.BASE/'audit.json')==z['core'] and file_sha(HERE/'p4498_verify.py')==z['core_script']
         and file_sha(HERE/'p4498_complete.py')==z['script'],'manifest')
    prior98()
    for k,v in z['stages'].items():
        d=prev98.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def testrows(q):return q['cases'][DEV:]
N=1360
def masks99(q):
    reg=np.asarray(orig.paths.role(testrows(q)))
    n=np.array([len(r['ids']) for r in testrows(q)])
    sel=reg==2;valid=reg!=0
    need(np.array_equal(valid.sum(1),n) and np.array_equal(sel.sum(1),pre.parts(q)[1][DEV:]),'roles')
    need(np.all(sel.sum(1)>0) and np.all(valid.sum(1)>sel.sum(1)),'nonempty')
    return sel,valid&~sel,n
def stats99(q,y,p,ctrl=None):
    return fitstat(y,p,np.zeros_like(y) if ctrl is None else ctrl,fam(q))
def one99(y,j):
    return y[680*j:680*(j+1)]
def delta99(y):
    return y[::8]+y[6::8]-y[2::8]-y[4::8],y[1::8]+y[7::8]-y[3::8]-y[5::8]
def dbl(y):
    return np.stack(delta99(y),1)
def minus(y):
    return (y-y[np.arange(len(y))^4])[np.arange(len(y))%8<4]
def save99(d,q,ref):
    save(d/'source.json',dict(grid=digest(q),parent=ref))
