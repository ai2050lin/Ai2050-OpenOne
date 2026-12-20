"""P4494, same exposed Qwen3 NP panel. Local signed preflights, no uploading."""
from p4493_base import *
import p4493_base as prev93,p4493_cells as cells,p4493_trial as trial,p4493_trace as tr,p4492_stress as stress
BASE=prev93.BASE.parent/'p4494'
REF94='df2c2a038e35a7c7f1c15874c31c8dd6bbb785a24677e48563d776758c99a8d9'
EX94=['p4493_predict.py','p4493_trace.py','p4493_trial.py','p4493_cells.py','p4493_verify.py','p4494_base.py']
def plan94(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan93(entry,key,title,hyp,method,rule,dict(parent93=REF94,**settings),EX94+list(extra),gpu)
    plan['title']=plan['title'].replace('P4493','P4494')
    tag='p4494-'+key
    plan['dataset'].update(id=tag,exposure='P4493 existing 85 matched genera 44 evaluation families, 47 dev genera. No independent blind data.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='白色、尺度、末位接收状态、问法、词形、部位与同属近邻、共同高增益方向、量化误差。')
    validate_plan(plan)
    return plan,q,s
def prior94():
    need(file_sha(prev93.BASE/'audit.json')==REF94,'P4493')
    z=read(prev93.BASE/'audit.json')
    need(z['script']==file_sha(HERE/'p4493_verify.py'),'audit')
    prior93()
    for k,v in z['stages'].items():
        d=prev93.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'],'prior '+k)
N=HOLD*2
def vectors(q):
    return stress.donor_vectors(q).reshape(3,N,256).transpose(1,0,2).astype(float)
def natural():
    return np.load(cells.D/'gradient.npy')[:,1:4].astype(float)
def truth(mode):
    return center(np.load(fac.D/'scores.npz')[mode][:,[2,18,20]])
def dist(x):
    return ((x[:,1:]-x[:,:1])**2).sum(-1)
def gap(x):
    v=dist(x)
    return v[:,1]-v[:,0]
def hit(a,b0):return (1+match.signs(a)*match.signs(b0))*.5
def rate(v,mask,f):
    return ratio((v*mask).reshape(85,-1).sum(1),mask.reshape(85,-1).sum(1),f)
def sw():
    return (np.arange(N)+HOLD)%N
def rel(a,b0):return float(np.linalg.norm(a-b0)/max(1e-15,np.linalg.norm(b0)))
def applyJ(J,d):
    return np.einsum('nki,nsi->nsk',J,d,optimize=True)
def crosscheck(q):
    rows=cases92(q)
    for i,j in enumerate(sw()):
        need(all(rows[i][k]==rows[j][k] for k in ['taxon','field','noun','name','family','genus']),'frame identity')
    return rows
