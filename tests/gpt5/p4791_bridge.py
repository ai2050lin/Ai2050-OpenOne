"""Exploration only. Repeat the frozen upstream design after each of the 209 generated stems."""
from p4791_late import *
B=R/'bridge'
def bridge(panel,upper):
    assert upper
    out=[]
    for j,r in enumerate(panel):
        for arm,variant in zip(['raw','G','U','GU','match','rescue','swap'],[0,1,2,3,4,3,0]):
            out.append(dict(seq=5*j+variant,orig=5*j,row=r['row'],form=r['form'],arm=arm,tokens=[],text='',stop=None,logit=[],lp=[],rival=[]))
    return out
if __name__=='__main__':
    if 'prepare'in sys.argv:
        check_write(B,10<<30);assert not(B/'seal.json').exists()
        doc=read(L/'glm.json');doc['upper']=True
        for k in ['seq','spans']:doc[k]=[x for x in doc[k]for _ in range(5)]
        write(B/'panel.json',read(L/'panel.json'));write(B/'glm.json',doc)
        write(B/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in [B/'panel.json',B/'glm.json',B/'plan.md',L/'seal.json',L/'glm/outputs.json',src/'p4791_bridge.py',src/'p4791_run.py',src/'p4791_late.py',src/'p4791_late_check.py']})
    else:
        import p4791_run as eng
        eng.R=B;eng.design=bridge;eng.MAX=24;eng.go('glm')
