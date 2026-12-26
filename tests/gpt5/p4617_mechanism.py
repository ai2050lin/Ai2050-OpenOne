"""Conditional calibration only. Fit from old masks, coefficients frozen before q4 mask run."""
from p4617_freeze import *
import itertools
bits=[1,2,4,8]
pairs=list(itertools.combinations(bits,2))
masks=[m for m in range(16) if m.bit_count()>=2]
def features2(x,a,b):
    u,v=x[a],x[b]
    return np.stack([u,v,u*v,u**2,v**2],axis=-1)
def diff(x):
    d=x.copy()
    for a in bits:
        for m in range(16):
            if m&a:d[m]-=d[m-a]
    return d
def expand(d):
    v=d.copy()
    for a in bits:
        for m in range(16):
            if m&a:v[m]+=v[m-a]
    return v
def learn():
    check_write(J,1<<24)
    assert not (J/'coeff.npy').exists()
    old=np.load(Z/'late1/scores.npy').astype(float)
    x=center(old-old[:1])
    c=diff(x);assert abs(expand(c)-x).max()<1e-9
    out=np.zeros((4,6,2,5))
    for fold in range(4):
        tr=families[test]%4!=fold
        for j,(a,b)in enumerate(pairs):
            f=features2(x[:,tr],a,b).reshape(-1,5)
            y=c[a+b,tr].flatten()
            for ix,n in enumerate([2,5]):
                w=f[:,:n]
                out[fold,j,ix,:n]=np.linalg.solve(w.T@w+np.eye(n)*.1,w.T@y)
    np.save(J/'coeff.npy',out)
    write(J/'coeff.json',dict(time=time.strftime('%F %T'),src=sha(Path(__file__)),coeff=sha(J/'coeff.npy'),masks=masks,pairs=pairs,formula=['u','v','uv','uu','vv']))
    print('coeff',out.shape)
if __name__=='__main__':learn()
