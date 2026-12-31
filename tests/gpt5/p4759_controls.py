"""Exploratory, post-freeze length and scene-overlap controls, never change the primary gates."""
from p4759_score import *
def paired(v,mask):
    # Equal weight to each family represented, equal within family to each eligible row.
    x=v.reshape(32,4);m=mask.reshape(32,4)
    a=np.array([z[h].mean() for z,h in zip(x,m) if h.any()])
    assert len(a)
    b=np.random.default_rng(4759).choice(a,(2000,len(a))).mean(1)
    return [float(a.mean()),*np.quantile(b,[.025,.975]).tolist()]
def controls(k):
    doc=read(R/f'{k}.json')
    p=prompts();tr={r['scene']for r in p[:T]}
    bothnew=np.repeat(np.array([not any(p[T+i]['scene'] in tr for i in j) for j in test.reshape(32,4)]),4)
    f,lp,a,b,c=logits(k);x=a[:,test]
    lengths=f['mask'].sum(1).reshape(N,4)[test]
    valid=lengths[:,:2,None]==lengths[:,None,2:]
    matched=valid.any((1,2));identical=(np.sort(lengths[:,:2])==np.sort(lengths[:,2:])).all(1)
    contrasts=x[:,:,:2,None]-x[:,:,None,2:]
    z=(contrasts*valid).sum((2,3))/np.maximum(valid.sum((1,2)),1)
    y=interaction(np.load(R/k/f"h{doc['at']}.npy")[-1,T:])[test].astype(float)
    pred=np.load(R/k/'pred.npz')['y'][-1][:,test].astype(float)
    direction=cos(pred,y)
    d={}
    for name,m,keep in [('equal',z,matched),('same_lengths',diff(a)[:,test],identical),('new_scenes',diff(a)[:,test],bothnew),('all',diff(a)[:,test],np.ones(len(test),bool))]:
        good=m[0]>0
        d[name]=dict(n=int(keep.sum()),families=int(keep.reshape(32,4).any(1).sum()),win=int((good&keep).sum()),
            lost=int((good&keep&(m[2]<=0)).sum()),damage=paired(m[0]-m[2],keep),vsSingle=paired(m[6]-m[5],keep),
            vsShift=paired(m[6]-m[8],keep),vsRandom=paired(m[6]-m[9],keep),rescue=paired(m[6]-m[2],keep),
            fourVsProjected=paired(direction[1]-direction[2],keep),cosine=paired(direction[1],keep),vsSingleCos=paired(direction[1]-direction[0],keep))
    return d
if __name__=='__main__':
    write(R/'controls.json',{k:controls(k)for k in MODELS})
