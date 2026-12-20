"""P4504 fixed query-part signal. Previous grid and preflights are immutable."""
from p4503_base import *
import p4503_base as prev03,p4503_impact as impact,p4503_groups as groups,p4503_partners as parts
import p4503_bridge as bridge,p4503_split as split3
BASE=prev03.BASE.parent/'p4504'
REF04='0cf6fdd838960cf30282f51be724ebdddd574b9a51d21651d5efded7513ea794'
EX04=['p4503_'+k+'.py' for k in 'interaction select runner positions engine split groups address bridge partners impact verify'.split()]+['p4504_base.py']
def plan04(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan03(entry,key,title,hyp,method,rule,dict(parent03=REF04,**settings),EX04+list(extra),gpu)
    plan['title']=plan['title'].replace('P4503','P4504')
    tag='p4504-'+key
    plan['dataset'].update(id=tag,exposure='P4503 same exposed 85 genus pairs, two wordings. No new holdout.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='分词长度、名称词片与后继词位置、末位残差、接收语境、两头原值与剂量、舍入与部位差。')
    plan['acquisition']['capture'].update(targets=['B25/H15','B25/H30','B28/H6','B30/H5','B34/U9998'],boundary='Answer before B23, attention to prefix, fixed B25 shift and B28/B30 controls, final color logits.')
    validate_plan(plan);return plan,q,s
def prior04():
    path=prev03.BASE/'audit.json'
    need(file_sha(path)==REF04,'P4503')
    z=read(path)
    need(file_sha(HERE/'p4503_verify.py')==z['script'],'verify')
    prior03()
    for k,v in z['stages'].items():
        d=prev03.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def fixed(q):
    h=f64(np.load(split3.D/'h25.npy')).astype('f')
    mean=bridge.by_family(q,h[:,3]-h[:,2])
    need(np.array_equal(mean,mean[np.arange(N)^3]) and np.array_equal(mean,mean[np.arange(N)^2]),'fixed')
    return mean
def lengths(q):
    strata(q)
    rows=testrows(q)
    lens=np.array([len(r['ids']) for r in rows]);n=np.array([len(r['spans']['N']) for r in rows])
    for r in rows:
        j=r['spans']['N'];need(j==list(range(min(j),max(j)+1)),'name span')
    for j in [1,2,3]:
        p=np.arange(N)^j
        need(np.array_equal(lens-lens[p],n-n[p]),'length')
    return lens,n
def masks04(q):
    n=lengths(q)[1][:680].reshape(85,2,2,2)
    need(np.array_equal(n[:,0],n[:,1]),'parts')
    return {str(d):(n[:,0]==n[:,0].reshape(85,4)[:,np.arange(4)^d].reshape(85,2,2)) for d in [1,2,3]}
def risk04():
    x=np.load(parts.D/'scores.npz');y=np.load(split3.D/'scores.npz')
    def tops(k):return x[k][:,31,:11].argmax(1),y[k][:,26,:11].argmax(1)
    a,b=tops('native');c,d=tops('tail32')
    f=a!=b;s=f&(a==c)&(b==d)
    need(f.sum()==54 and s.sum()==26,'risk')
    return f,s
def read03(mode,pooled=False):
    x=np.load(bridge.D/'scores.npz')[mode]
    o=16 if pooled else 0
    return x[:,[2+o,10+o],:11].astype(float)
def strata04(q,x):
    # Contrast within genus, one independent unit per genus. One direction, lexical forms separate.
    for j,fr in enumerate(FRAMES):
        for k in ['species','double']:
            yield fr+'_'+k,segment(x,j,k)
