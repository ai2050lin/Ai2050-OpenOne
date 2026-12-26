"""Unprotected main colour control, analytic only, after angle1."""
from p4622_base import *
def main():
    check_write(U,1<<20)
    K=np.load(C/'kernel1/bank.npz')['K']
    ix=np.arange(51)[:,None]*28+np.arange(2)
    gram=K[ix[:,:,None],ix[:,None,:]]
    def calc(K):
        n=np.sqrt(K.diagonal(axis1=1,axis2=2))
        p=np.minimum(6/n**2,2/n)
        K=K*p[:,:,None]*p[:,None]
        return (K[:,0,1]/(n*p).prod(-1),.5-K[:,0,1]/((n*p)**2).sum(1))
    cos,frac=calc(gram)
    # Primary inverse solution with neighbour and leaf guards, different objective.
    w=np.load(C/'edits.npz')['weights'][1]
    m=w@K@w.transpose(0,2,1)
    nr=np.sqrt(m.diagonal(axis1=1,axis2=2))
    c=m[:,0,1]/nr.prod(-1)
    a=valid('angle1')
    for k,h in read(a/'plan.json')['code22'].items():assert sha(U.parent.parent/k)==h
    assert abs(ci(c,test)[0]-read(a/'result.json')['main']['cos'][0])<1e-6
    out=dict(raw=ci(cos,test),fraction=ci(frac,test),protected=ci(c,test),diff=ci(c-cos,test))
    print(out);write(U/'control.json',out)
if __name__=='__main__':main()
