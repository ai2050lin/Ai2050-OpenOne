"""Exploratory readout geometry only. No edit, no scaling selected on aliases."""
from p4653_geometry import *
def calc(tag):
    check_write(B,10<<20)
    q=read(B/'qualification.json');ds=q['dirs'];n=len(ds)
    ii=np.array([[o[k]for k in 'abc']for o in ds])
    j=np.arange(n);st=np.array([o['strict']for o in ds])
    assert all(o['new']==1 for o in ds)
    base=np.load(root(tag)/'y.npy')[:-2].reshape(-1,6,11)[ii].reshape(n,18,11).astype(float)
    # rank one readout cost to beat all 10 colours. negative for pre-existing blue.
    cost=np.delete(base,1,-1).max(-1)-base[...,1]
    assert (cost[st]>0).all()
    train=np.array([not o['heldout'] for o in q['items']])
    out={};raw=[];pair=j^1
    def check(key,x):
        factor=x[:,0].copy()
        assert np.all(factor>.9999)
        # Only teach from the English question. Test whether any scalar would work as a geometric upper bound.
        level=(cost[:,0]+.25)/factor
        hit=x*level[:,None]>cost
        safe=(~hit[:,6:]).all(1)
        def stats(at):
            v=st&at
            return [int(v.sum()),int((v&v[pair]).sum()//2)]
        bound=np.full_like(x,np.inf);np.divide(cost,x,out=bound,where=x>1e-10)
        floor=bound[:,:6].max(1);ceiling=bound[:,6:].min(1)
        any_=(floor<ceiling)
        out[key]=dict(taught=stats(hit[:,0]),rewrite=stats(hit[:,1]),alias=stats(hit[:,2:6].all(1)),clean=stats(safe),
            full=stats(hit[:,:6].all(1)&safe),possible=stats(any_),positive=stats((x[:,:6]>0).all(1)),
            separation=stats(x[:,:6].min(1)>x[:,6:].max(1)))
        for i in j:
            raw.append(dict(arm=key,index=i,strict=st[i],target=q['items'][ii[i,0]]['names'][0],level=level[i],floor=floor[i],ceiling=ceiling[i],
                **{'sim'+str(k):x[i,k]for k in range(18)}))
    check('uniform',np.ones_like(cost))
    for h in [0,4,8,14,20]:
        rawh=np.load(root(tag)/('h%d.npy'%h))[:-2].astype('d').reshape(len(train),6,2,-1)
        for r in range(2):
            if h==0 and r:continue
            a=rawh[:,:,r]
            a=normalized(a-a[train].mean(0))
            targets=a[ii].reshape(n,18,-1)
            weight=(targets*targets[:,:1]).sum(-1)
            check(('name' if not r else 'last')+str(h),weight)
    csvfile(tag+'_window.csv',raw);write(B/(tag+'_window.json'),out)
    for k,v in out.items():print(tag,k,*[v[j]for j in ['alias','clean','full','possible','positive','separation']])
if __name__=='__main__':
    for tag in tags:calc(tag)
