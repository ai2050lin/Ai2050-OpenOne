"""Fixed multi-output ridge. No held-out answers or intervention states."""
from p4686_panel import *

levels=[8,14,20]
def outputs(scores,rows):
    index=np.arange(len(rows))
    goal=[r['goal'] for r in rows]
    def margin(key):
        z=scores[key].astype(float)
        y=z[index,goal].copy()
        z[index,goal]=-np.inf
        return y-z.max(1)
    blocks=[]
    for k in levels:
        m=lambda key:margin(f'{k}_{key}')
        half=m('half')
        random=np.mean([m('random'+str(i)) for i in range(3)],0)
        wrong=np.mean([m('other'+str(i)) for i in range(2)],0)
        blocks.append(np.column_stack([half,random-half,wrong-half,m('full')-m('C'),scores[f'{k}_half']]))
    return np.stack(blocks,1)
def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
def features(path,k):
    bag=np.load(path/'bag.npy')
    if not k:
        return [bag]
    h=np.load(path/f'h{k}.npy')
    delta=h[np.arange(len(h))^1]-h
    return [bag,h[:,0],h[:,-1],h.mean(1),delta[:,0],delta[:,-1],delta.mean(1)]

def predict(tag,train,dest):
    assert not (dest/'arms.npz').exists()
    y=outputs(np.load(train/'arms.npz'),read(B/f'{tag}_dev.json'))
    n=len(y)
    m=len(np.load(dest/'bag.npy'))
    result={}
    for mode in ['known','novel']:
        # known uses development objects under all prompts; novel uses only frames 0/1 in development.
        groups=np.arange(n+m)%8
        used=np.arange(n) if mode=='known' else np.flatnonzero(groups[:n]<4)
        cells=groups if mode=='known' else groups%2
        def center(v):
            means=np.stack([v[used[cells[used]==j]].mean(0) for j in range(int(cells.max())+1)])
            return means[cells]
        baseline=center(y)
        result[mode+'_template']=baseline[n:]
        residual=(y-baseline[:n])[used].reshape(len(used),-1)
        for k in [0,*levels]:
            grams=[]
            for a,b in zip(features(train,k),features(dest,k)):
                x=np.concatenate([a,b],axis=0).astype(np.float64)
                x=normalize(x-center(x))
                grams.append(x@x[used].T)
            similarity=np.mean(grams,0)
            kernel=.75*similarity+.25*similarity**2
            coeff=np.linalg.solve(kernel[used]+.4*np.eye(len(used)),residual)
            result[f'{mode}_{k}']=baseline[n:]+(kernel[n:]@coeff).reshape(m,3,15)
    path=dest/'forecast.npz'
    assert not path.exists() and all(np.isfinite(x).all() for x in result.values())
    np.savez(path,**result)
    write(dest/'locked.json',dict(time=time.strftime('%F %T'),digest=sha(path),code=sha(Path(__file__)),
        development=sha(train/'done.json'),features={f.name:sha(f)for f in [dest/'bag.npy',*[dest/f'h{k}.npy'for k in levels]]},
        labels=['half','random-half','other-half','full-C','half logits x11'],targets=levels))
