"""Post-opening diagnostics, never used for model selection."""
from p4582_stats import *
def extra():
    sel=keep&paired&same
    sc=np.load(TEST/'score.npy').reshape(N,2,2,11,11).astype(float)
    pred=sc.argmax(-1)
    q=(ok[:,::-1,None]&sel[:,None,None])&np.ones((1,1,2),bool)
    hit=pred==gold[:,None,None,None]
    e=np.var(sc-sc[:,:,:,9:10],axis=-1)
    origin=un(np.load(ENTRY/'h8.npy'));h=origin
    errors=[];bias=0
    for s in range(24):
        b0=np.load(FIT/f'block{s}.npz')['bias'];bias=bias+b0
        target=un(np.load(TEST/f's{s+1}.npy'))
        delta=target-h
        errors.append(agg(np.stack([norm2(delta),norm2(delta-b0)],1),id0,j>=0))
        h=target
    z=np.array(errors)
    simple={}
    for k,i in [('attention',z[::2]),('mlp',z[1::2]),('all',z)]:
        x=i.sum(0)
        simple[k]=ratio(x[:,0]-x[:,1],x[:,0],keep)
    x=agg(np.stack([norm2(h-origin),norm2(h-origin-bias)],1),id0,j>=0)
    simple['free']=ratio(x[:,0]-x[:,1],x[:,0],keep)
    vs={}
    for label,sel0 in [('strict',q),('different',np.broadcast_to((keep&paired&~same)[:,None,None],(N,2,2)))]:
        tally=agg((hit[:,:,:,2].astype(float)-hit[:,:,:,3])*sel0,np.arange(N),keep).sum((1,2))
        d=sel0.sum((1,2))
        stats=ratio(tally,d,d>0)
        vs[label]=dict(n=int(sel0.sum()),hits=hit[sel0].sum(0).tolist(),topAdvantage=stats,closer=int((e[sel0,2]<e[sel0,3]).sum()),farther=int((e[sel0,2]>e[sel0,3]).sum()))
    out=dict(scope='exploratory after opening',mean=simple,behavior=vs,valid_pieces=int(keep[id0].sum()),novel_pieces=int((keep&novel)[id0].sum()))
    save(OUT/'diagnostic.json',out)
    print(out)
if __name__=='__main__':extra()
