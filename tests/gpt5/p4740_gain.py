"""Exploratory only: additive slope alignment, calibration-cohort stability, and in-context effects."""
from p4740_score import *
def extra(tag):
    d=R/tag;f=np.array([r['frame']for r in read(R/(tag+'.json'))['rows']])
    n=len(f);i=np.arange(n);alt=i^1
    L=dict(zip(read(d/'rows_arms.json'),center(np.load(d/'scores.npz')['logits'].astype(float))))
    e=np.load(d/'rows_early.npz');base=e['p14'];avg=e['mean'];cap=e['cap']
    m=np.load(d/'rows_map.npz');z=m['z'].astype(float);dz=z[2]-z[1]
    h=float(m['half']);D=L['D'];J=L['J'];S=(L['plus']-L['minus'])/(2*h)
    stack=center(np.load(d/'rows_track.npz')['levels'].astype(float))
    levels=(stack[:,1]-stack[:,2])/(2*h)
    direction=avg[3:14]/np.linalg.norm(avg[3:14])
    def frame(x):return np.stack([x[f==a].mean(0)for a in range(16)])[f]
    def res(x):return x-frame(x)
    trace={}
    for k,fn in dict(total=lambda x:x,within=res,format=lambda x:x-x[alt],within_format=lambda x:res(x-x[alt])).items():
        vec=np.array([fn(x) for x in levels])
        t=fn(S)
        def delta(q):return np.diff(q,axis=0,prepend=np.zeros_like(q[:1]))
        a=t@direction
        aligned=((delta(vec)*t).sum((1,2))/sq(t).sum())
        gain=((delta(vec)@direction)@a)/sq(a)
        assert abs(aligned.sum()-1)<.01 and abs(gain.sum()-1)<.01
        trace[k]=dict(aligned=aligned.tolist(),gain=gain.tolist(),err=[err(q,t).sum()/sq(t).sum()for q in vec])
    # precomputed calibration pool, arbitrary subsets of the 32 never used in test
    residual=(np.load(d/'calibration.npz')['truth']-np.load(d/'cal_early.npz')['p14']).reshape(32,16,-1)
    rng=np.random.default_rng(4740);acc=[]
    def sample(o):
        x=o[:,14:25];s=o[:,3:14];w=np.clip(o[:,2:3],-cap,cap);y=x+s*w
        return [gaps(x,D).mean(),err(s,S).mean(),gaps(y,J).mean(),int((top(x)==top(D)).sum()),int((top(y)==top(J)).sum()),
                int(((top(x)==top(D))&(top(y)==top(J))&(top(D)!=top(J))).sum())]
    for j in range(256):
        choice=rng.choice(32,16,replace=False)
        acc.append(sample(base+residual[choice].mean(0)[f]))
    zero=sample(base);few=sample(e['14n16'])
    # test data are not used for any correction, frame residual mean is for variance accounting only
    compare=dict(zero=zero,few=few,qs=np.quantile(acc,[.05,.5,.95],axis=0).tolist(),beats_zero=[int((np.array(acc)[:,i]>zero[i]).sum()) for i in (3,4)])
    def sharp(x):return np.mean((x**2).sum(1))
    def measure(x,y):
        return {name:sharp(fn(x)-fn(y)) for name,fn in dict(total=lambda x:x,globalMean=lambda x:x.mean(0,keepdims=True),
          format=lambda x:frame(x)-x.mean(0),within=res).items()}
    parts={}
    for k in ('p14','14global','14n16','14wrong'):
        x=e[k]
        parts[k]=dict(D=measure(D,x[:,14:25]),S=measure(S,x[:,3:14]),dz=measure(dz[:,None],x[:,2:3]))
    # Recombine full +/- measured perturbations into estimates of threshold crossing.
    r=e['14n16'];sd=r[:,3:14];dose=np.clip(r[:,2],-cap,cap)
    def thresholds(x,s,w):
        a=top(x);sg=np.sign(w)
        gap=x[i,a,None]-x;speed=sg[:,None]*(s-s[i,a,None])
        cost=np.divide(gap,speed,out=np.full_like(gap,np.inf),where=speed>1.e-10)
        j=cost.argmin(1);t=cost[i,j];swap=t<abs(w);real=top(J)!=top(D)
        return dict(called=int(swap.sum()),correct=int((swap&real&(j==top(J))&(a==top(D))).sum()),
            hit_true_start=int(((a==top(D))&real).sum()),right_sign=int(((np.sign(dz)==sg)&real).sum()),
            median_abs_dose_real=float(np.median(abs(w[real]))) if real.any()else None)
    bound={k:thresholds(*t)for k,t in dict(few=(r[:,14:25],sd,dose),trueD=(D,sd,dose),trueDS=(D,S,dose),trueDZ=(D,sd,dz),linear=(D,S,dz)).items()}
    # Same true start: distinguish estimated sign vs magnitude of dz.
    for k,v in dict(trueSign=np.sign(dz)*abs(dose),trueMagnitude=np.sign(dose)*abs(dz)).items():
        bound[k]=thresholds(D,sd,v)
    result=dict(trace=trace,cohort=compare,error=parts,threshold=bound)
    write(R/(tag+'_gain.json'),result)
    print(tag,compare,trace['within']['gain'],bound['trueMagnitude'])
if __name__=='__main__':
    for k in sys.argv[1:]or list(MODELS):extra(k)
