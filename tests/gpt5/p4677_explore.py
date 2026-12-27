"""Exploratory audit. Remove the across-object response separately for each prompt."""
from p4677_metrics import *


def individual(y):
    return y-y.reshape(80,2,*y.shape[1:]).mean(0)[idx%2]


def audit(tag):
    d=B/tag[0]
    rows,z,anon,arms=loaded(tag)
    E={}
    for mode,(s,w,v) in modes.items():
        y=center((z[:,flip]-z)[:,s])
        E[mode]={}
        for key in ["op","negative","null"]:
            x=center((arms[key]-z)[:,s])
            hit=(arms[key][:,s].argmax(2)==target[:,flip][:,s])
            tbase=(z[:,s].argmax(2)==target[:,flip][:,s])
            u=individual(y)
            delta=individual(x)
            E[mode][key]=dict(centered_R=interval((delta-u)**2,den=u**2,kind="R"),
                      same_group_wrong=interval((delta[idx^2]-u)**2,den=u**2,kind="R"),
                      gain_over_swap=interval((delta[idx^2]-u)**2-(delta-u)**2,den=u**2),
                      switch_on_direct_ok=int(hit[ (z[:,8:].argmax(2)==target[:,8:]).all(1)&valid].sum()),
                      baseline=int(tbase[valid].sum()),n=int(hit[valid].size),
                      whole_flip=int(hit[valid].all(1).sum()))
    # Mean vector geometry before any normalization; signed contrast computed per name.
    traces=[]
    f=np.load(d/"last.npy",mmap_mode='r')
    trace=np.load(d/"trace.npz")["states"]
    for k,h in enumerate(f):
        h=h[:12*n].reshape(n,12,-1).astype(float)
        c=(h[:,0:8:4]-h[:,1:8:4]-h[:,2:8:4]+h[:,3:8:4])/4
        direct=(h[:,9::2]-h[:,8::2])/2
        def cos(x,y):
            return (x*y).sum(-1)/np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1e-30)
        assert np.allclose((c*c).sum(2).mean(1),trace[k,0,:,2],rtol=.0001,atol=.0001)
        if k:
            traces.append([k,*[cos(a[:,0],a[:,1]).mean() for a in [c,direct]],
                          cos(c,direct).mean(),cos(individual(c),individual(direct)).mean()])
    E["trajectory_columns"]=["hs","cross_wordings","direct_wordings","cross_direct","cross_direct_centered"]
    E["trajectory"]=traces
    write(B/(tag+"_explore.json"),E)
    print(tag, np.round(traces[27],4))
    for mode in modes:
        print(mode,E[mode]['op'])


if __name__=="__main__":
    for tag in models:
        audit(tag)
