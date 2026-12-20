"""P4507. Reuse P4506 questions, reference arms, and previous negative controls."""
from p4506_base import *
import p4506_base as prev06,p4506_replay as rr06,p4506_suffix as sf06,p4506_cross as cr06,p4506_unit as u06
BASE=prev06.BASE.parent/'p4507'
REF07='b6b021c75465cf48072bd70f2b1d23b951ca11ad20177c9f1d086d368c2be48b'
EX07=['p4506_'+k+'.py' for k in 'terminal entry replay contract overlap risk value suffix intersection cross unit counter verify'.split()]+[
    'p4507_base.py','p4507_mediation.py','p4507_fixture.py','p4507_capture.py']
def budget07(path):return check_write(path,(1024+72)*2**20)
def launch07(root,design,run,score,prior,gpu):
    budget07(root)
    root.parent.mkdir(exist_ok=True)
    launch(root,design,run,score,prior,gpu)
def runner07(d):return live.runner(d)
def prior07():
    path=prev06.BASE/'audit.json';need(file_sha(path)==REF07,'P4506 manifest')
    z=read(path);need(file_sha(HERE/'p4506_verify.py')==z['script'],'verify')
    prior06()
    for k,v in z['stages'].items():
        d=prev06.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             digest(read(d.parent/'offline_plan.json'))==v['plan']==read(d.parent/'local_scope.json')['plan'],'input '+k)
def plan07(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan06(entry,key,title,hyp,method,rule,dict(parent06=REF07,field_budget_mib=1024 if gpu else 0,**settings),
        EX07+list(extra),gpu)
    plan['title']=plan['title'].replace('P4506','P4507')
    tag='p4507-'+key
    plan['dataset'].update(id=tag,exposure='Known P4506 same reference flower pairs. Post-discovery analysis. No new held-out entities.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='天然末位与物种互换、词数和词形、白色读出偏差、平行通路、门值与残差幅度、BF16 舍入。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B28/H7','B30/H5','B30/H6','B34/U9998','B34/U9999'],
         boundary='Natural B19,21,22,23,25,27 Q/K/V and name reads, target heads and peer E at B23, B34 product swaps. Native and FP32 replay from B28. '+key)
    validate_plan(plan);return plan,q,s
def check07(m,h):
    ix=read(m.D/'index.json')
    need(file_sha(m.D/'index.json')==h and ix['state']=='completed' and src.inventory(m.D)==ix['files'],'stage '+m.ROOT.name)
def data07(d):
    x=np.load(d/'scores.npz')
    for k in ['native','tail32']:
        y=center(x[k])
        yield k,dict(eleven=y,ten=ten(y),white=y[...,9:10]*np.sqrt(1.1))
def views07(z):
    for j,fr in enumerate(FRAMES):
        for k in ['single','double']:
            yield fr+'_'+k,[segment(z[:,i],j,k) for i in range(z.shape[1])]
