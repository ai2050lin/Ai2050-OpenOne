"""Full-vocabulary, per-family metrics for two independently controlled inputs."""
import numpy as np
from colon_cache_cross import ARMS

def floating(words):
    return (words.astype(np.uint32)<<16).view(np.float32)
def logp(words):
    v=floating(words).astype(np.float64);m=v.max()
    return v-m-np.log(np.exp(v-m).sum())
def top(words):
    v=floating(words);i=int(v.argmax());x=float(v[i]);v[i]=-np.inf;j=int(v.argmax())
    return [i,x,j,float(v[j])]
def score(cells,ids):
    ref=logp(cells['native',ids[0]]);prob=np.exp(ref)
    distances={k:max(0.,float(prob@(ref-logp(u)))) for k,u in cells.items()}
    summary={}
    for j,a in enumerate(ARMS[1:],1):
        c,w,t=distances[a,ids[0]],distances['native',ids[j]],distances[a,ids[j]]
        summary[a]=dict(C=c,W=w,T=t,I=t-c-w)
        if ids[j]==ids[0]:assert w==0 and t==c
    summary.update(E=summary['noun']['C']-summary['rotated']['C'],V=summary['noun']['W']-summary['noun']['C'],I=summary['noun']['I'])
    return distances,summary

def panels(rows):
    panels={}
    for split in ('discovery','holdout'):
        part=[r for r in rows if r['split']==split];valid=[r for r in part if r['eligible']]
        panel=dict(n=len(part),valid=len(valid),material=len(valid)>=max(24,.8*len(part)))
        if valid:
            panel['arms']={a:{k:float(np.mean([r['effects'][a][k] for r in valid])) for k in 'CWTI'} for a in ARMS[1:]}
            panel['summary']={};ix=np.random.default_rng(3256).integers(len(valid),size=(50000,len(valid)))
            for k in ('E','V','I'):
                v=np.array([r['effects'][k] for r in valid]);lo,hi=np.quantile(v[ix].mean(1),[.01/12,1-.01/12])
                panel['summary'][k]=dict(mean=float(v.mean()),median=float(np.median(v)),positive=int(sum(v>0)),ci=[float(lo),float(hi)])
            panel['subgroups']={}
            for a in ARMS[1:]:
                j=ARMS.index(a)
                groups={}
                for r in valid:
                    lab='same' if r['ids'][j]==r['ids'][0] else ('space' if not r['words'][j].strip() else 'other')
                    groups.setdefault(lab,[]).append(r)
                panel['subgroups'][a]={lab:dict(n=len(rr),C=float(np.mean([r['effects'][a]['C'] for r in rr])),W=float(np.mean([r['effects'][a]['W'] for r in rr])),T=float(np.mean([r['effects'][a]['T'] for r in rr])),I=float(np.mean([r['effects'][a]['I'] for r in rr]))) for lab,rr in groups.items()}
        panels[split]=panel
    return panels
