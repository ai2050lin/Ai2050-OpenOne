from p4617_metrics import *
L=P/'p4618'
methods=['solo','dual','joint','dual_eq','difference_eq']
def solve():
    check_write(L,1<<24)
    k=np.load(J/'capture2/kernel.npy')[test,:4,:4]
    y=base17[test,:4].astype(float)
    goal=np.clip((y.max(-1)-y[np.arange(len(y)),:,new[test]]).max(-1)+2,4,12)
    def norm(v):return np.sqrt(np.einsum('nai,nij,naj->na',v,k,v))
    c=np.zeros((len(k),2,4));dual=c.copy();targets=c.copy()
    for i in range(2):
        ids=[i,i+2]
        c[:,i,i]=goal/k[:,i,i]
        dual[:,i,ids]=np.linalg.solve(k[:,ids][:,:,ids],np.repeat(goal[:,None,None],2,axis=1))[:,:,0]
        targets[:,i,ids]=goal[:,None]
    joint=np.linalg.solve(k,targets.transpose(0,2,1)).transpose(0,2,1)
    assert np.max(abs(joint@k-targets))<1e-7
    def scale(v):return v*(norm(joint)/norm(v))[:,:,None]
    sol=np.stack([c,dual,joint,scale(dual),scale((joint-joint[:,::-1])/2)])
    norms=np.stack([norm(v)for v in sol])
    assert np.allclose(norms[2:],norms[2])
    common=np.stack([norm(v.mean(1,keepdims=True))[:,0]for v in sol])
    p=L/'adapter.npz';assert not p.exists()
    np.savez(p,coeff=sol,norms=norms,common=common,goal=goal,test=test,methods=methods)
    write(L/'adapter.json',dict(time=time.strftime('%F %T'),sha=sha(p),src=sha(Path(__file__)),protocol=sha(L/'learning.md'),base=sha(J/'final.json')))
    print(np.percentile(goal,[0,50,100]),np.median(norms,axis=(1,2)))
if __name__=='__main__':solve()
