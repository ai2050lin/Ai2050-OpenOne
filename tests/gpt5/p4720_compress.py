"""Post-hoc cost and transfer diagnostics after observing first Qwen validation. No target fitting."""
from p4720_score import *
def estimate(tag):
    a=np.load(verified(tag,'basis')/'test.npz')
    val=np.load(verified(tag,'validate')/'test.npz')
    z=outputs(a,'profile')
    mix=val['dist']
    y=outputs(val,'profile')[80:]
    # learn scalar coefficients across test colors and order only on the first 80 receivers
    # z[receiver, order, layer, donor, color]
    def transfer(k,mode):
        pred=np.zeros_like(y);ops=[]
        for d in range(4):
            selected=np.array([d]) if mode=='donor'else (np.arange(4) if mode=='shared' else np.delete(np.arange(4),d))
            t0=np.take(z[:80],selected,axis=3)
            energy=(t0*t0).mean((0,1,3,4))
            chosen=np.array([j[energy[j].argmax()]for j in np.array_split(np.arange(12),k)])
            X=t0.transpose(0,1,3,4,2).reshape(-1,12)
            # X[:,chosen] @ w estimates full 12-layer response, no intercept
            w=np.linalg.lstsq(X[:,chosen],X,rcond=1.e-8)[0]
            pred[:,:,:,d]=np.einsum('nrlc,lp->nrpc',z[80:][:,:,chosen,d],w@mix.T)
            ops.append(dict(source=(14+chosen).tolist(),weights=w.tolist()))
        return dict(ops=ops,error=ci(np.sqrt(reg(pred-y)/reg(y))),interaction=ratio(within(pred),within(y)),
            perCurve=[ci(np.sqrt(reg(pred[:,:,j]-y[:,:,j])/reg(y[:,:,j])))for j in range(4)])
    r={mode:{str(k):transfer(k,mode)for k in [1,2,4,6,12]}for mode in ['shared','donor','other3']}
    full=read(R/(tag+'_score.json'))['stages']['all']['local'][0]
    assert max(abs(a['12']['error'][0]-full)for a in r.values())<1e-8
    write(R/(tag+'_compression.json'),r)
    for k,x in r.items():print(tag,k,[round(100*x[n]['error'][0],2)for n in x],x['1']['ops'][0]['source'])
if __name__=='__main__':
    for tag in MODELS:
        if (R/(tag+'_score.json')).exists():estimate(tag)
