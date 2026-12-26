from p4618_score import *
from p4618_freeze import statekernel
N=P/'p4619'
def outcomes(y,b):
    return np.stack([np.stack([np.stack([center(y[:,r,i+r]),*[center(y[:,r,j]-b[:,j]) for j in (i+1-r,i+4+r,i+5-r)]],1)for i in [0,2]],1) for r in (0,1)],1)
def main():
    check_write(N,1<<25)
    assert not (N/'predict.npz').exists()
    y=np.load(L/'edit1/scores.npy').astype(float)
    tr=outcomes(y[5:7,:,4:].transpose(1,0,2,3),y[0,:,4:])
    fold=np.repeat(families[test]%4,4)
    idx=(4*test[:,None]+np.array([0,2,1,3])).flatten()
    role=idx%4//2;gold=g[idx//4]
    a=features()
    pp=[]
    for s in [a[0],a[2],a[3],statekernel(8),statekernel(19)]:
        def sub(x):return s[x][:,x]
        K=(sub(idx)*2+sub(idx^1)+sub(idx^2))/4
        K+=.25*np.equal.outer(role,role)+.25*np.equal.outer(gold,gold)
        pp.append(fit(K,K,tr.reshape(len(idx),4,11),fold).reshape(tr.shape))
    np.savez(N/'predict.npz',pred=pp,fold=fold,idx=idx,train=tr)
    print(sha(N/'predict.npz'),np.bincount(fold))
if __name__=='__main__':main()
