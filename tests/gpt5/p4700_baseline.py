"""Post-hoc check: zero is a weak baseline for a nonnegative response amplitude."""
from p4700_score import *
def analyze(tag):
    aa=[]
    for dr in dirs(tag):
        a=np.load(dr/'arms.npz')
        y=center(a['base']).reshape(-1,4,11)
        ix=np.where(~np.eye(4,dtype=bool))[1]
        aa.extend(l2(center(a['dynamic'])-y[:,ix].reshape(-1,11)))
    fixed=float(np.median(aa))
    v=np.load(R/f'{tag}_matrix.npz')
    d,p=v['delta'],v['predictedDelta']
    data={'trainMedian':fixed}
    for key,f in [('focal',[0,1,6,7]),('anchor',[2,3,4,5])]:
        size,est=l2(d[:,f]),l2(p[:,f])
        absErr=abs(size-est)
        ctrl=abs(size-fixed)
        demeans=lambda z:z-z.mean((0,2),keepdims=True)
        actual=demeans(size);guess=demeans(est)
        data[key]=dict(constantError=float(ctrl.mean()),modelError=absErr.mean(),gain=ci(avg(ctrl-absErr)),
           corr=float(np.corrcoef(est.ravel(),size.ravel())[0,1]),demeaned=float(np.corrcoef(actual.ravel(),guess.ravel())[0,1]))
    write(R/f'{tag}_strength.json',data)
    print(tag,data)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyze(tag)
