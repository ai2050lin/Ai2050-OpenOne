"""Post hoc lexical boundary for B31/7212. Whole-word 'music' inside the test sentence only."""
from p4773_stats import *
import re
v=read(R/'single_input.json');fs=[np.load(R/f'single/part{k}.npz') for k in [0,384,768]]
g,u,z=[np.concatenate([q[key][:,:,9]for q in fs],axis=1)for key in ['g','u','z']]
win=np.concatenate([q['ids'][:,:,0]for q in fs])
with (release/'7212_cases.csv').open('w',encoding='utf8',newline='')as file:
    wr=csv.writer(file);wr.writerow('row panel domain source hasMusic gate up z damagedZ natural joint restored'.split())
    cells={}
    for i,r in enumerate(v['rows']):
        text=r['text'].split('Sentence: ')[-1].split('\n')[0]
        explicit=bool(re.search(r'\bmusic\b',text,re.I))
        wr.writerow([i,r['origin'],r['right'],text,int(explicit),g[0,i],u[0,i],z[0,i],z[1,i],*win[i,[0,1,8]]])
        k=f"{r['origin']}_{r['right']}_{int(explicit)}"
        cells.setdefault(k,[]).append(i)
    out={}
    for k,i in cells.items():
        out[k]=dict(n=len(i),negativeUp=int((u[0,i]<0).sum()),negativeGate=int((g[0,i]<0).sum()),meanZ=float(z[0,i].mean()),
            saved=int(((win[i,1]!=win[i,0])&(win[i,8]==win[i,0])).sum()),harm=int(((win[i,1]==win[i,0])&(win[i,8]!=win[i,0])).sum()))
        print(k,out[k])
    write(release/'lexical_check.json',out)
