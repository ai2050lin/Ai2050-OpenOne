"""Full factorial of three forward path interventions. One score per paired object block."""
from p4655_score import *
def rms(v):return boot(np.square(v))[0]**.5
def evaluate(tg):
    p=B/(tg[0]+'3')
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    spec=read(p/'spec.json')
    y=np.load(p/'out.npz')['scores'].astype(float)
    assert y.shape==(2,N,44,11)
    a=blue(y);b=f(y)
    assert np.max(np.abs(a-(y[...,1]-np.delete(y,1,-1).max(-1))))<1.e-6
    stats=dict(blue=(a[:,:,:2]>0).sum(1).tolist(),both=int((a[1,:,:2]>0).all(-1).sum()),
               bothStrict=int((a[1,strict,:2]>0).all(-1).sum()),rice=a[:,example,:2].tolist())
    for key,v in zip(['natural','learned','gain','smooth','smoothGain'],[a[0],a[1],a[1]-a[0],b[0],b[1]-b[0]]):
        tr=v[:,[1,0]]-v[:,:2];d={}
        for k in [8,14,26]:
            effects={};coeff={}
            for mask in range(1,8):
                ix=[spec.index([i,1-i,k,mask])for i in range(2)]
                effects[mask]=v[:,ix]-v[:,:2]
                coeff[mask]=effects[mask]-sum(c for j,c in coeff.items()if (j&mask)==j)
            assert np.max(abs(sum(coeff.values())-effects[7]))<1e-8
            effects['sum']=coeff[1]+coeff[2]+coeff[4]
            R={str(j):recovery(tr,t,group)for j,t in effects.items()}
            d[k]=dict(R=R,truthRMS=rms(tr),factorRMS={str(j):rms(t)for j,t in coeff.items()},
             rice={str(j):(v[example,:2]+t[example]).tolist()for j,t in effects.items()})
            # Positive gain means smaller squared error with the first compared condition.
            for j,i in [(7,2),(7,'sum'),(3,2),(6,2),(7,6)]:
                d[k][f'gain{j}_{i}']=boot((tr-effects[i])**2-(tr-effects[j])**2)
        stats[key]=d
    write(B/(tg+'_factor.json'),stats)
    print(tg,stats['blue'],stats['both'],stats['rice'],stats['gain'][26]['R'])
if __name__=='__main__':
    import sys
    for t in sys.argv[1:]or tags:evaluate(t)
