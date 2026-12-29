"""Supplement: reconstruct the measured two-dimensional response metric, plus within-pair orientation contrasts."""
from p4726_score import *
def tensor(tag):
    d=R/tag;z=np.load(d/'stages.npy').astype(float)
    v=np.stack([response(a)for a in z[:,0]]) # stage, E/F, pair, name, side, frame, question, word
    length=np.load(d/'source.npz')['length'].reshape(1,192,1,1,1,1)
    e,f=v[:,0],v[:,1]
    tensor=np.stack([norm2(e),(e*f).sum(-1),norm2(f)],-1)/(length[...,None]**2)
    np.save(d/'tensor.npy',tensor)
    def split(a):
        ee,ef,ff=np.moveaxis(a,-1,0)
        g=(ff-ee)/(ee+ff)
        rho=np.hypot(g,2*ef/(ee+ff))
        assert np.max(rho)<1.000001
        c=g/np.maximum(1e-20,rho)
        anis=(rho[...,1]-rho[...,0])*c.mean(-1)
        angle=(c[...,1]-c[...,0])*rho.mean(-1)
        assert np.max(abs(anis+angle-g[...,1]+g[...,0]))<1e-8
        return np.stack([g[...,0],g[...,1],rho[...,0],rho[...,1],anis,angle],-1)
    res={}
    for group,ids in groups.items():
        res[group]={}
        for a,label in enumerate(['latin','alias']):
            # equal weight on each pair, both organisms and both question forms
            m=tensor[:,ids,a]
            terms=split(m)
            pair=terms.mean((2,3))
            k=pair[-1,:,4:]
            boot=weights(len(ids))@k/len(ids)
            components=bounds(k.mean(0),boot,6)
            res[group][label]=dict(trace=pair.mean(1),interval=components)
    write(d/'tensor.json',serialize(res))
    print(tag,np.round(res['within']['latin']['trace'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:tensor(tag)
