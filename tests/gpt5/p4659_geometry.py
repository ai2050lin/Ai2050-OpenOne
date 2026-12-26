"""Two projected directions of the local Jacobian at fixed erased state."""
from p4659_base import *
modes=['open','swap','off']
methods=['mean','form','E','h4','h8','direct','vector']
def center(x):return x-x.mean(-1,keepdims=True)
def dot(a,b):return np.mean(a*b,axis=-1)
def energy(a):return dot(a,a)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-14)
def geometric(x,v):
    e=energy(x)
    assert np.min(e)>1.e-16
    A=dot(x,v)/e
    cost=energy(v)/e
    dose=np.clip(A/cost.clip(1.e-12),0,1)
    return np.stack([A,cost,dose],axis=-1)
def stage(tag,n):
    p=B/(tag[0]+str(n))
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    return p
def measured(tag,step):
    folder=stage(tag,step)
    raw=np.load(folder/'out.npz')
    return {k:center(raw[k].astype(float))for k in raw.files}
def local(y,mode,half=False):
    z=lambda k:y[mode+'_'+k]
    e=z('erase')
    suffix='2'if half else ''
    scale=8 if half else 4
    return z('native')-e,scale*(z('dp'+suffix)-z('dm'+suffix)),scale*(z('vp'+suffix)-z('vm'+suffix))
def select_pairs():
    items=read(B/'panel.json')
    gold=np.array([a['gold']for a in items])
    eligible=np.ones(len(items),bool)
    counts={}
    for tag in tags:
        screen=stage(tag,2)
        scores=np.load(screen/'scores.npy')
        hit=(scores.argmax(-1)==gold[:,None]).all((0,2))
        counts[tag]=int(hit.sum())
        eligible&=hit
    counts['both']=int(eligible.sum())
    pairs=[]
    for key in dict.fromkeys(a['bin']for a in items):
        pool=[i for i,a in enumerate(items)if a['bin']==key]
        pool.sort(key=lambda i:not eligible[i])
        for i in range(0,len(pool)-1,2):
            group=pool[i:i+2]
            pairs.extend(dict(items[k],index=k,both=bool(eligible[group].all()))for k in group)
    for tag in tags:
        rows=read(B/(tag+'.json'))[::2]
        def tokens(row):return set(row['ids'][row['start']:row['end']])
        for i,a in enumerate(pairs):
            a.setdefault('distinct',True)
            for offset in [0,len(items)]:
                u,v=[rows[pairs[k]['index']+offset]for k in (i,i^1)]
                assert u['end']==v['end'] and u['start']==v['start']
                a['distinct'] &= not bool(tokens(u)&tokens(v))
    for name in ['both','all','distinct']:
        group=[a for a in pairs if name=='all'or (a['both']and a[name])]
        counts[name+'_pairs']=len(group)//2
        counts[name+'_groups']=len(set(a['group']for a in group))
    print(counts)
    write(B/'pairs.json',pairs)
    write(B/'screen.json',counts)
    return pairs
