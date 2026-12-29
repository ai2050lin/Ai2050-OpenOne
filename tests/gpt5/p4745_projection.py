"""Post-hoc, synthetic null only. Random Gaussian projection conditional on each real triplet.
Independent per row, not a whole-head null, cannot treat draws as extra empirical samples."""
from p4745_score import *
def compare(k):
    d=R/k;data=np.load(d/'trace.npz');h=np.load(d/'track.npz')['late']
    w=h[-1,:N].astype(float)-h[0,:N];del h
    i=np.arange(N);A=w-w[i^2];B=w[i^1]-w[i^7];C=w[i^5]-w[i^7]
    unit=lambda v:v/norm(v)[:,None]
    a,b,c=map(unit,[A,B,C]);ab=dot(a,b);ac=dot(a,c);bc=dot(b,c)
    u=data['entry'][:N]
    assert abs(u-ab+ac).max()<1e-6
    # Gaussian isotropy: per-coordinate covariance equals the input Gram.
    r=np.sqrt(1-ab**2);s=(bc-ab*ac)/r;l=np.sqrt(np.maximum(0,1-ac**2-s**2))
    rng=np.random.default_rng(4745);records={}
    def metrics(y):
        return [y.mean(),int(((u<=0)&(y>0)).sum()),int(((u>0)&(y<=0)).sum()),np.sqrt(((u-y)**2).mean()),np.corrcoef(u,y)[0,1]]
    for key in ['lin0','lens0','ownBoth','output']:
        records[key]=metrics(data[key][:N])
    for dim in [10,64]:
        v=[]
        for j in range(64):
            z,t,vv=rng.normal(size=(3,dim,N))
            def sim(x):return (x*z).sum(0)/np.sqrt((z*z).sum(0)*(x*x).sum(0))
            v.append(metrics(sim(ab*z+r*t)-sim(ac*z+s*t+l*vv)))
        records['random'+str(dim)]=np.mean(v,0).tolist()
    write(R/f'{k}_projection.json',records)
    print(k,records)
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:compare(k)
