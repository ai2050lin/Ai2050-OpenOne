"""Supplementary GLM only. Cross actual first category with the same taxonomic panel, at fixed amplitude."""
import p4789_run as engine
from p4789_results import *
H=R/'hierarchy'
sources={'flower':[2,6,264],'plant':[0,1,22],'furniture':[261,262,35]}
receivers=[*range(32),263]
subset=receivers+[261,262,264,35]
def design(cases):
    out=[]
    for j,x in enumerate(cases):
        i=x['id']
        for f in (0,1):
            actions={'raw':None}
            if i in receivers:
                actions.update(off=None,active=None,self=2*j+(1-f),restore=2*j+f)
                for k,v in sources.items():
                    for t in v:actions[k+str(t)]=2*subset.index(t)+f
            for name,src in actions.items():
                out.append(dict(seq=2*j+f,row=i,arm=name,source=src,form=f,tokens=[],text='',stop=None,logit=[],lp=[],rival=[]))
    return out
def prepare():
    check_write(H,10<<30)
    assert not (H/'seal.json').exists()
    panel=[rows[i]for i in subset];write(H/'panel.json',panel)
    G=grid(records('glm'));doc=read(R/'glm.json')
    for term,v in sources.items():
        for i in v:
            for f in [0,1]:
                y=G[i,f]['raw']
                assert y['top'].strip()==term and y['stop']!='limit'
    for key in ('seq','spans'):doc[key]=[doc[key][2*i+f] for i in subset for f in (0,1)]
    write(H/'glm.json',doc);print(len(panel),len(design(panel)),doc['shared'])
    write(H/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [R/'seal.json',R/'glm'/'done.json',src/'p4789_hierarchy.py',H/'plan.md',H/'glm.json',H/'panel.json',src/'p4789_run.py']})
if __name__=='__main__':
    if 'prepare'in sys.argv:prepare()
    else:
        assert all((R/t/'done.json').exists()for t in MODELS)
        for path,h in read(R/'seal.json').items():assert sha(ROOT/path)==h
        engine.R=H;engine.design=design
        engine.go('glm')
