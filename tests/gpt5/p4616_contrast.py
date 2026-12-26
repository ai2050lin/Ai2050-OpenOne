"""Exploratory decomposition after freezing all interventions."""
from p4616_analysis import *
def main(kind):
    check_write(Z,1<<24)
    y=np.load(valid(kind+'1')/'scores.npy').astype(float)[:,:,:8,:]
    v=center(y-y[:1])
    z=v.reshape(len(y),51,4,2,11)
    common=sq((z[:,:,:,0]+z[:,:,:,1])/2)
    diff=sq((z[:,:,:,0]-z[:,:,:,1])/2)
    both=np.stack([common,diff],-1).mean(2)
    assert np.allclose(both.sum(-1),sq(v).mean(2))
    out={}
    for key,mask in strata().items():
        def b(x):return ci(x[mask],test[mask])
        doc=out[key]=dict(energy=summary(both[:,mask].transpose(1,0,2),test[mask]))
        if kind=='transfer':
            doc.update(aliasGain=b(both[5]-both[4]),aliasOverAvg=b(both[6]-both[4]),
                       centerGain=b(both[8]-both[9]),positive=b(both[3]-both[2]))
        if kind=='late':
            shp=np.zeros((51,4,2))
            for path in itertools.permutations(range(4)):
                a=0
                for i in path:
                    c=a+2**i
                    shp[:,i]+=(both[c]-both[a])/24
                    a=c
            assert np.allclose(shp.sum(1),both[15])
            doc.update(byRole=[b(shp[:,r])for r in range(4)],reread=b(both[14]-both[1]))
        z0=(y[0,mask].argmax(-1)==g[test[mask],None])
        wrong=(y[1 if kind=='transfer' else 15,mask].argmax(-1)!=g[test[mask],None])
        success=y[:,mask].argmax(-1)==g[test[mask]][None,:,None]
        doc.update(damaged=int((z0&wrong).sum()),recovered=(success&(z0&wrong)).sum((1,2)).tolist(),additional=((~success)&z0&~wrong).sum((1,2)).tolist())
    write(Z/(kind+'Contrast.json'),out)
    print({k:v for k,v in out['all'].items()if k!='energy'})
if __name__=='__main__':main(sys.argv[1])
