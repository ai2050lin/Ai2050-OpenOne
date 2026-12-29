"""Post-hoc checks for ratio instability, location of cancellation and natural common vs individual errors."""
from p4725_score import *
def diagnostics(tag):
    d=R/tag
    ds=read(R/f'{tag}.json')['records'];sel=[i for i,r in enumerate(ds)if r['group']=='fresh'and r['form']=='n']
    y=np.load(d/'scores.npy').astype(float)[:,sel]
    z=y[0,...,0,:11]
    fore=np.load(d/'forecast.npz')
    split={}
    for k,v in fore.items():
        e=margins(v[0,sel][...,0,:11]-z)
        split[k]=[np.sqrt(np.mean(e.mean(1)**2)),np.sqrt(np.mean((e-e.mean(1,keepdims=True))**2))]
    # Diagnostics on the same attribute and answer set, without switched scoring.
    sq=np.stack([(center(np.take(y[...,q,:]-y[:1,...,q,:],cols,axis=-1))**2).sum((2,4)) for q,cols in enumerate(ranges25)],-1)
    def contrasts(r):
        g=lambda i:r[...,i,:,:]
        orig=g(4)-g(2)
        return np.stack([orig,g(16)-g(15),g(18)-g(17),g(13)-g(12),g(19)-g(20),g(6)-g(14),g(2)-g(10),g(4)-g(10)],-2)
    def comp(s):
        ratios=1-s/s[...,1:2,:,:]
        return contrasts(ratios.mean(-2,keepdims=True)).squeeze(-3)
    n=len(sel)
    def sim(s):
        x=1-s/s[...,1:2,:,:]
        return contrasts(x).mean(-3)
    raw=sim(sq.sum(1))
    boot=weights(n)@sq.swapaxes(0,1).reshape(n,-1)
    yboot=sim(boot.reshape(-1,*sq.shape[:1],*sq.shape[2:]))
    influence=sim(sq.sum(1)[None]-sq.swapaxes(0,1))
    pos=sim(sq.swapaxes(0,1))
    rec=dict(names=['own','attSwap','resSwap','bothSwap','altMinusWrong','sameMinusOtherQ','GminusRandom','UminusRandom'],effect=raw,interval95=ci(raw,yboot,1),leaveOneMin=influence.min(0),leaveOneMax=influence.max(0),positivePairs=(pos>0).sum(0),split=split)
    # Atlas entry per pair and layer. Cancellation is signed. Orthogonal parts by construction cancel.
    trace=np.load(d/'trace.npy')
    with (d/'atlas.csv').open('w',newline='')as file:
        w=csv.writer(file)
        w.writerow('record pair form frame task block gNorm uNorm dNorm cosGU gd ud queryG queryU queryD cosBefore cancellation'.split())
        for (k,i,f,q),v in np.ndenumerate(trace[...,0]):
            row=trace[k,i,f,q]
            w.writerow([i,ds[i]['i'],ds[i]['form'],f,q,k,*row,1-row[2]**2/max(1e-25,row[0]**2+row[1]**2)])
    write(d/'diagnostics.json',serialize(rec))
    print(tag,split,np.round(rec['interval95'],3))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diagnostics(tag)
