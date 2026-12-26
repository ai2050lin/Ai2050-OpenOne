"""Post hoc positive control. Threshold fixed by the calibration gallery only.
No hidden-state intervention. Assumes access to the name span and language/frame group centre."""
from p4653_geometry import *
def run(tag):
    check_write(B,10<<20)
    q=read(B/'qualification.json')
    ii=np.load(B/(tag[0]+'2b')/'learn.npz')['ii']
    ds=q['dirs'];n=len(ds);j=np.arange(n)
    idx=np.array([[o[k] for k in 'abc']for o in ds])
    assert not set(idx.flatten())&set(ii) and len(ii)==90
    strict=np.array([o['strict'] for o in ds])
    scores=np.load(root(tag)/'y.npy')[:-2].astype(float).reshape(-1,6,11)
    cost=np.delete(scores,1,-1).max(-1)-scores[...,1]
    assert np.all(cost[idx[strict]]>0)
    out={};rows=[]
    for layer in [8,0]:
        x=np.load(root(tag)/('h%d.npy'%layer))[:-2,0].astype(float).reshape(len(scores),6,-1)
        # Same centering as window. No test information in the direction or threshold.
        train=np.array([not o['heldout'] for o in q['items']])
        z=normalized(x-x[train].mean(0))
        pos=(z[ii,:1]*z[ii]).sum(-1)
        needed=np.full_like(pos,np.inf)
        np.divide(cost[ii]+.25,pos,out=needed,where=pos>0)
        minimum=np.maximum(0,needed.max(1))
        valid=np.isfinite(minimum)
        level=float(np.median(minimum[valid]))
        assert np.isfinite(level)
        def stats(key,w):
            hit=(w*level>cost[idx])
            teach=hit[:,0,0];alias=hit[:,0,2:].all(-1);full=hit[:,0].all(-1)
            safe=~hit[:,1:].any((1,2))
            ok=strict&full&safe
            pair=(ok&ok[j^1])
            out[key]=dict(level=level,calValid=int(valid.sum()),teach=int((strict&teach).sum()),aliases=int((strict&alias).sum()),full=int((strict&full).sum()),preserve=int((strict&safe).sum()),exact=int(ok.sum()),pairs=int(pair.sum()//2),examples=np.where(ok)[0].tolist())
            for k in j:
                rows.append(dict(arm=key,index=k,level=level,teach=int(teach[k]),full=int(full[k]),safe=int(safe[k]),strict=int(strict[k]),pair=int(pair[k]),**{'gap'+str(m):v for m,v in enumerate((w[k]*level-cost[idx[k]]).flatten())}))
        for role in ['self','wrong','all']:
            v=z[idx[:,int(role=='wrong')],0]
            w=(z[idx]*v[:,None,None]).sum(-1)
            stats(role+str(layer),w if role!='all' else np.ones_like(w))
    write(B/(tag+'_reader.json'),out);csvfile(tag+'_reader.csv',rows)
    for key,v in out.items():print(tag,key,*(v[k]for k in ['level','calValid','teach','full','preserve','exact','pairs']))
if __name__=='__main__':
    for t in tags:run(t)
