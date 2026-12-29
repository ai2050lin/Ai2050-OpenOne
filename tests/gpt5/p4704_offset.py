"""Exploratory template residual prediction. Requires an unlabelled batch at inference."""
from p4704_predict import *
def main(tag):
    root=R/tag[0]
    if tag!='qwen':assert (R/'offset_lock.json').stat().st_mtime_ns<(root/'arms.npz').stat().st_mtime_ns
    old.verify(R/'offset_lock.json')
    y=targets(root)
    train=y[:n].reshape(n,-1);mu=train-demean(train)
    original=dict(np.load(R/f'{tag}_pred.npz'))
    assert np.allclose(mu,original['frame'])
    ans={}
    for k in [0,8,14]:
        g=gram(root,k)
        g=demean(g)
        g=np.hstack([demean(a.T).T for a in np.hsplit(g,2)])
        u=regress(train-mu,g)
        assert abs(u-demean(u)).max()<1e-6
        ans['h'+str(k)]=mu+u
    np.savez(R/(tag+'_offset.npz'),**ans)
    o={}
    for j,key in enumerate(keys[:3]):
        norm=np.sqrt((y[:n,j]**2).mean(0))
        def loss(p):return sumg(((p.reshape(y[n:].shape)[:,j]-y[n:,j])/norm)**2)
        den=loss(mu)
        score={k:1-loss(a)/den for k,a in ans.items()}
        record={}
        for k,v in score.items():
            delta=ci(v-score['h0'])
            record[k]=dict(R=ci(v),vsLex=delta,vsRaw=ci(v-1+loss(original[k])/den),
                    gain=bool(ci(v)[1]>0 and delta[1]>0))
        o[key]=record
        print(tag,key,[(k,np.round(w['R'],4).tolist(),w['gain'])for k,w in record.items()])
    write(R/f'{tag}_offset.json',o)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:main(tag)
