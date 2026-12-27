"""Opened-row robustness follow-up, excluded from primary intervals."""
from p4682_panel import *
from p4680_metrics import Group,endpoint
for tag in sys.argv[1:] or models:
    path=B/(tag[0]+'i')
    old.verify(B/'input_lock.json')
    for name,h in read(path/'done.json').items():assert sha(path/name)==h
    rows=read(B/f'{tag}_test.json')
    z=np.load(path/'arms.npz')
    s=np.array([r['source']for r in rows])
    y=np.array([r['goal']for r in rows])
    g=np.arange(len(y))//16
    same=np.array([len(r['spans'][0])==len(r['spans'][1]) for r in rows])
    m={k:endpoint(v.astype(float),s,y)['margin'] for k,v in z.items()}
    info=np.load(path/'components.npz')
    out=dict(nMatch=[int(info['pairs'+str(k)].sum()) for k in range(28,36)],first={k:float(v[0])for k,v in m.items()})
    for key,mask in [('all',s!=y),('equal',(s!=y)&same),('unequal',(s!=y)&~same)]:
        if not mask.any():continue
        G=Group(g,mask)
        contr=dict(deltaN=m['both']-m['E'],deltaE=m['both']-m['N'],interaction=m['both']-m['E']-m['N']+m['base'],cut=m['ctrl']-m['cut'],keep=m['keep']-m['ctrlkeep'])
        out[key]=dict(rows=int(mask.sum()),families=G.n,lead={k:G.stat(v) for k,v in m.items()},
            wins={k:int((mask&(v>0)).sum())for k,v in m.items()},effects={k:G.stat(v)for k,v in contr.items()},
            sizes={k:G.stat(info[k].astype(float))for k in ['E','N','both','cos']})
    write(B/f'{tag}_input.json',out)
    print(tag,sum(out['nMatch']),out['all']['wins'],out['all']['effects'])
