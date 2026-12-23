"""Local differential at base vs actual three-step LoRA. No refitting. Scientific donor and neighbor."""
from p4585_effects import *
def inspect():
    tr=verify85('train1');ev=verify85('reload1')
    sc=np.load(ev/'scores.npz');out={}
    a,g=t.load(GR/'B13D.pt',map_location='cpu',weights_only=True)
    k=np.load(GR/'kernel.npz')['B13D'][jsonread(MAT)['selected'],::6,::6].reshape(-1,2)
    den=k[np.arange(len(k)),np.arange(len(k))%2]
    x=np.arange(52);other=k[x,(x%2)^1]
    keep={}
    for epoch in (1,2,3):
        state=t.load(tr/f'adapter{epoch}.pt',map_location='cpu',weights_only=True)
        for j,arm in enumerate(ARMS85):
            A,B=[u[j*52:(j+1)*52] for u in (state['A'],state['B'])]
            def dot(ii):
                return ((a[ii]@A.transpose(1,2))*(g[ii]@B)).sum((1,2)).numpy()
            pred=np.stack([dot(x),dot(x^1)],1)
            rate,norm2,expected=np.load(tr/f'update{epoch-1}.npy')[j*52:(j+1)*52].T
            if epoch==1 and j%2==0:
                need(np.allclose(pred[:,0],expected,rtol=2e-4,atol=.00005),'training step')
            obj=out.setdefault(arm,dict(linear=[],nominal=[]))
            obj['linear'].append(pred.mean(0).tolist())
            obj['nominal'].append(float(expected.mean()))
            if epoch!=3:continue
            y=relative(margin(sc['arm'][j])-margin(sc['base'])[:,None])[:,:,[0,6]].reshape(-1,2)
            def err(z):return (1-((y-z)**2).sum(0)/(y*y).sum(0)).tolist()
            obj.update(observed=y.mean(0).tolist(),R=err(pred),
                absMean=np.abs(y-pred).mean(0).tolist(),ratio=float(y[:,1].mean()/y[:,0].mean()),
                neighbor_given_target_R=err(y[:,0,None]*np.column_stack([np.ones(len(k)),other/den]))[1],
                uniform_given_target_R=err(y[:,0,None])[1])
            keep[arm]=np.stack([pred,y],1)
            print(arm,obj)
    save(R85/'linear_limit.json',out)
    np.savez(R85/'linear_limit.npz',**keep)
if __name__=='__main__':inspect()
