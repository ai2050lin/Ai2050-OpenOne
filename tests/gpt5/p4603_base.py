from p4602_score import *
R=D
E=P/'p4603'
G=R/'grad1/local'
ref='919a4ebca93fde2e26a9958ae267b404281131d85758a878386082c6a6a0ed29'
use=[0,1,2,3,6,7,8,9]
receivers=[4,10,13,15]
methods=['latin','right','wrong']
def parent63():
    check_write(E,16*2**30)
    check(R/'final.json',ref)
    for k,h in jsonread(R/'final.json')['files'].items():check(ROOT/k,h)
    return material62()
def launch63(tag,fn,**kw):
    doc=parent63()
    p=initial82(tag)
    old=jsonread(R/'grad1/offline_plan.json')
    need(p['snapshot']==old['snapshot']and p['choices']==old['choices'],'model')
    p['code'].update(old['code'])
    p.update(phase=4603,parent=ref,design=dict(n=len(doc['pairs']),material=sha(R/'panel.json'),protocol=sha(E/'protocol.md'),offline=True,**kw))
    p['environment'].update(weight_change='reversible B19 low-rank adapter')
    for a in Path(__file__).parent.glob('p4603_*.py'):p['code'][a.name]=sha(a)
    b.gpu.__globals__['D']=E;b.gpu(p,fn)
def valid63(tag):
    d=E/tag/'local';ix=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(p['phase']==4603 and p['offline'] and ix['state']=='completed' and p['parent']==ref,'stage')
    check(d.parent/'offline_plan.json',ix['plan']);check(E/'protocol.md',p['design']['protocol'])
    for k,h in ix['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    return d
def f63(s,c):
    i=t.arange(len(s),device='cuda')
    return s[i,c]-s.masked_fill(t.arange(11,device='cuda')[None]==c[:,None],-t.inf).logsumexp(-1)
