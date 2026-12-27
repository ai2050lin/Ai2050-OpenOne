"""Post hoc exact accounting of four-cell failures; no classifier or threshold selection."""
from p4677_metrics import *


def run():
    metrics=[read(B/(t+'_metrics.json')) for t in models]
    both=np.zeros(n,bool)
    both[list(set(metrics[0]['direct_ok_ids'])&set(metrics[1]['direct_ok_ids']))]=True
    out={}
    for tag,x in zip(models,metrics):
        z=np.load(B/tag[0]/"scores.npy")[:n].astype(float)
        m=margin(z)[:,:8].reshape(n,2,4)
        b=m.mean(2)
        r,p,c=contrasts(margin(z)).transpose(2,0,1)
        threshold=np.maximum(abs(r+p)-b,abs(r-p)+b)
        assert np.allclose((m*np.array([1,-1,-1,1])).min(2),c-threshold)
        wins=(z[:,:8].argmax(2)==target[:,:8]).reshape(n,2,4).all(2)
        assert np.all((~wins|(c>=threshold))[valid])
        ok=np.zeros(n,bool)
        ok[x["direct_ok_ids"]]=True
        out[tag]={}
        for label,mask in [('all',valid),('direct',ok),('both',both)]:
            q=np.stack([np.ones_like(wins),c>0,c>abs(b),c>threshold,wins],axis=-1)[mask].sum(0)
            out[tag][label]=q.tolist()
            print(tag,label,q.tolist())
        out[tag]['watermelon']={k:a[1].tolist() for k,a in dict(b=b,r=r,p=p,c=c,threshold=threshold).items()}
        print(out[tag]['watermelon'])
        i,j=np.where((labels[:,0,None]==labels[None,:,1])&(labels[:,1,None]==labels[None,:,0])&
                     valid[:,None]&(idx[:,None]<idx[None,:])&(idx[:,None]%2==idx[None,:]%2))
        d=(margin(z)[:,9::2]-margin(z)[:,8::2])/2
        reverse=dict(pairs=np.stack([i,j],1).tolist(),names=int(len(np.unique(np.r_[i,j]))),
                     cross=((c[i]>0)&(c[j]>0)).sum(0).tolist(),
                     direct=((d[i]>0)&(d[j]>0)).sum(0).tolist(),
                     cross_wins=(wins[i]&wins[j]).sum(0).tolist())
        out[tag]['reverse']=reverse
        print(len(i),{k:v for k,v in reverse.items() if k!='pairs'})
    write(B/'boundary.json',out)


if __name__=="__main__":
    run()
