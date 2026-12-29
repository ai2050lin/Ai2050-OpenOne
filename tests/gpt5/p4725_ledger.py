"""Supplementary diagnostics. Separate alignment, response size, output cancellation and reference scale."""
from p4725_score import *
def ledger(tag):
    d=R/tag
    ds=read(R/f'{tag}.json')['records'];sel=[i for i,r in enumerate(ds)if r['group']=='fresh'and r['form']=='n']
    y=np.load(d/'scores.npy').astype(float)[:,sel]
    geo=np.load(d/'trace.npy')[-4,sel].astype(float)
    g,u,L,c,ge,ue= [geo[:,None,...,i,None]for i in range(6)]
    out=[]
    def dot(a,b):return (a*b).sum((0,1,4))
    for q,cols in enumerate(ranges25):
        x=center(np.take(y,cols,axis=-1))
        def row(a):return a[:,:,:,q:q+1,:]
        delta=x-x[1:2]
        t0,a,b=map(row,delta[[0,2,4]])
        den=dot(t0,t0)
        hit=2*dot(t0,b-a)/den
        cost=(dot(a,a)-dot(b,b))/den
        E,F=map(row,(x[[6,8]]-x[[7,9]])/2)
        # Directional interpolation at exactly ||d||. True, unscaled G/U reconstructed only to first order.
        pg=row(ge)*E+np.sqrt(np.maximum(1-row(ge)**2,0))*F
        pu=row(ue)*E-np.sqrt(np.maximum(1-row(ue)**2,0))*F
        actualG,actualU=map(row,(x[[2,4]]-x[[3,5]])/2)
        scale=lambda a,b:1-dot(a+b,a+b)/(dot(a,a)+dot(b,b))
        err=dot(pg-actualG,pg-actualG)+dot(pu-actualU,pu-actualU)
        var=dot(actualG,actualG)+dot(actualU,actualU)
        # Exact secants at native amplitude using removal of one term at a time.
        g0=row(delta[22]);u0=row(delta[21])
        joint=t0-g0-u0
        out.append(dict(alignment=hit.mean(),size=cost.mean(),sum=(hit+cost).mean(),nativeCancel=scale(g0,u0).mean(),jointFraction=(dot(joint,joint)/den).mean(),orthRatio=(dot(F,F)/dot(E,E)).mean(),fit=1-(err/var).mean(),baseRMS=np.sqrt(den.mean()/len(sel)/2/len(cols)),corr=dot(g0,u0).mean()/np.sqrt(dot(g0,g0).mean()*dot(u0,u0).mean())))
    write(d/'ledger.json',serialize(out))
    print(tag,np.round([[r[k] for k in r]for r in out],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:ledger(tag)
