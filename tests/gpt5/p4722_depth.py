"""Post hoc depth pattern. Genus is the bootstrap unit; no per-layer choice for new interventions."""
from p4722_predict import *
def extract(tag):
    folder=R/tag
    f=np.load(folder/'test.npz'); _,L=form(tag)
    cos=f['branch'][:,:,:,off].mean(-1)
    hs=f['hs'][:,:,off].mean(-1)
    n=len(cos);idx=np.argmin(cos[:,1,test].mean(1))
    result=dict(trough=int(idx),all_layers=cos[:,:,test].mean(2).tolist(),hs=[None]+hs[1:,test].mean(1).tolist())
    rng=np.random.default_rng(4722)
    for label,mask in [('all',test),('equal',test[L[test]==0]),('longer',test[L[test]!=0])]:
        a=cos[:,:,mask];z=a[:,1];h=hs[:,mask]
        mat=np.stack([h[1],h[8],h[14],h[-1],h[1]-h[-1],z[-4],z[-1],z[-1]-z[-4],(a[:,0]-z).mean(0)])
        w=rng.multinomial(len(mask),np.ones(len(mask))/len(mask),size=5000)
        ci=np.quantile(w@mat.T/len(mask),[.025,.975],axis=0)
        result[label]=dict(n=len(mask),metrics=np.c_[mat.mean(1),ci.T].tolist())
    print(tag,'trough',idx,'last minus B-4',np.round(result['all']['metrics'][7],3),'equal',np.round(result['equal']['metrics'][7],3),'A-z',np.round(result['all']['metrics'][8],3))
    write(folder/'depth.json',result)
if __name__=='__main__':
    for tag in MODELS:extract(tag)
