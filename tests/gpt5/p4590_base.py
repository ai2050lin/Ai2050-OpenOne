from p4589_score import *
from p4582_dev import initial82
P89=D
D=P/'p4590'
PRE89='d7ac76eb083a92bd5b1af12462516d411e1131f3b13592ed671b2022b6e2cb2f'
def check90():
    setup();check_write(P,14*2**30)
    check(P89/'final.json',PRE89)
    for k,h in jsonread(P89/'final.json')['files'].items():
        if k.endswith('.py') or k.endswith(('panel.json','pool.json','test1/local/scores.npz','protocol.md')):check(ROOT/k,h)
    verify(TR)
def stage90(stage,fn,extra):
    check90();p=initial82(stage)
    need(ix['snapshot']==p['snapshot']and ix['choices']==p['choices'],'model')
    check(D/'panel.json',jsonread(D/'seal.json')['panel'])
    check(D/'pred.npz',jsonread(D/'seal.json')['pred'])
    p.update(phase=4590,parent=PRE89)
    p['design']=dict(protocol=sha(D/'protocol.md'),seal=sha(D/'seal.json'),panel=sha(D/'panel.json'),offline=True,precision='FP32',**extra)
    for f in Path(__file__).parent.glob('p4590_*.py'):p['code'][f.name]=sha(f)
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D
    b.gpu(p,fn)
def verify90(stage):
    check90();d=D/stage/'local';info=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(p['phase']==4590 and p['offline'] and info['state']=='completed' and p['parent']==PRE89,'stage')
    check(d.parent/'offline_plan.json',info['plan'])
    for k,h in info['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    for k in ['seal.json','panel.json','protocol.md']:check(D/k,p['design'][k.split('.')[0]])
    need(jsonread(D/'seal.json')['time']<info['start'],'time')
    return d
