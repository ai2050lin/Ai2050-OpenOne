"""Secondary controls on opened data. Orthogonally remove the two mean changes per edge."""
from p4656_stats import *
def run(tg):
    a=B/(tg[0]+'2');b=B/(tg[0]+'5')
    out={};sel=lengths(tg)
    V=np.load(a/'g13_4.npz')['G'][2:,360:,360:].mean(0)
    F=np.kron(np.eye(76),contrast)
    gram=F@V@F.T
    P0=np.kron(np.eye(2),np.ones((1,38))/38)
    mean=np.kron(P0,np.eye(4))
    G=gram@mean.T
    K=gram-G@np.linalg.pinv(mean@G,hermitian=True)@G.T
    assert abs(mean@K).max()<1.e-6
    M=K.reshape(76,4,76,4)
    z=np.einsum('iaja->ij',M)
    u=z/np.sqrt(np.outer(np.diag(z),np.diag(z)))
    idx=np.arange(38)
    gain=u[idx,idx+38]-u[idx,match+38]
    out['orthogonal']=ci(gain)
    out['orthogonalSameLength']=bootstrap(gain[sel],g[sel])
    y=margin(np.load(b/'scores.npy').astype(float));q0=np.load(a/'y.npy')[90:]
    ok=(q0.argmax(-1).reshape(2,38,4)==np.array([d['gold']for d in ds])[None,:,None]).all((0,2))
    both=ok&ok[match]
    out.update(pairedCorrect=int(both.sum()),matched=int(sel.sum()))
    for n,lang in enumerate(languages):
        d=((y[:,n]-y[0,n])**2).mean(-1)
        value={}
        for j,label in [(3,'wrong'),(4,'matchedNorm'),(5,'mean')]:
            gap=d[j]-d[2];v=avg@gap
            stats=dict(positiveGroups=int(sum(v>0)))
            for name,mask in [('qualified',both),('length',sel)]:
                weights=np.stack([(g==k)&mask for k in np.unique(g[mask])])
                weights=weights/weights.sum(1)[:,None]
                stats[name]=float((weights@gap).mean()/(weights@d[1]).mean())
            value[label]=stats
        out[lang]=value
    write(B/(tg+'_check.json'),out)
    print(tg,out)
if __name__=='__main__':
    for tg in tags:run(tg)
