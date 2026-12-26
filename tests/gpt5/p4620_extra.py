from p4620_report import *
from p4618_freeze import statekernel
def seal():
    check_write(B,1<<24)
    assert not (B/'edit2/scores.npy').exists() and not (B/'more.npz').exists()
    sol=np.load(B/'solver.npz');f=np.load(B/'forecast.npz');ix=f['ix'];fold=f['fold']
    arr=sol['change'][2].reshape(51,2,7,4).copy()
    loc=np.load(B/'capture1/labels.npy')[:,4,:,0]
    arr[:,:,4]*=np.where(loc[:,None]==11,1,-1)
    def group(i,r,h):
        sel=[r,r+2]if h==0 else [1-r,3-r]
        return arr[:,r,i][:,sel]
    pairs=[(0,0),(1,0),(0,1),(5,0),(5,1),(4,0),(4,1)]
    y=np.stack([np.stack([group(i,r,h)for i,h in pairs],-1)for r in [0,1]],1)
    sim=features();p=[]
    for k in [sim[0],sim[2],sim[3],statekernel(8),statekernel(19)]:
        def sub(v):return k[v][:,v]
        K=(sub(ix)*2+sub(ix^1)+sub(ix^2))/4
        K+=.25*np.equal.outer(ix%4//2,ix%4//2)+.25*np.equal.outer(g[ix//4],g[ix//4])
        p.append(fit(K,K,y.reshape(204,-1),fold).reshape(y.shape))
    assert not (B/'edit2/scores.npy').exists()
    np.savez(B/'more.npz',source=y,pred=p)
    write(B/'more.json',dict(time=time.strftime('%F %T'),sha=sha(B/'more.npz'),code=sha(Path(__file__))))
if __name__=='__main__':seal()
