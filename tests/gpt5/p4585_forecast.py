"""Score the frozen exploratory gradient-free alias responses against actual updates."""
from p4585_measure import *
def report():
    check(R85/'early.npz',jsonread(R85/'early.json')['file'])
    early=np.load(R85/'early.npz');sc=np.load(verify85('step1')/'scores.npz')
    fc=np.load(GR/'forecast.npz')
    out={}
    for arm in ARMS:
        v=out[arm]={}
        q=relative(margin(sc[arm][:,:,0])-margin(sc['base'])[:,None])[:,:,[3,9]]
        g=q[:,:,0]-q[:,:,1]
        for i,lab in enumerate(['avg','lex','lex8','lex814','full']):
            z=early[arm+str(i)] if i<4 else relative(fc[arm])[:,:,[3,9]]
            gap=z[:,:,0]-z[:,:,1]
            hit=(1+np.sign(gap*g))/2
            v[lab]=dict(mse=float(np.mean((q-z)**2)),gapMSE=float(np.mean((g-gap)**2)),
                gapR=float(1-np.sum((g-gap)**2)/np.sum(g**2))if np.sum(g**2)>0 else None,
                gapHit=interval(hit.mean(1),np.arange(len(g))),nonzero=int((abs(g)>1.e-5).sum()))
        print(arm,[(k,round(x['mse'],6),round(x['gapHit']['value'],4),x['gapR'])for k,x in v.items()])
    save(R85/'early_score.json',out)
if __name__=='__main__':report()
