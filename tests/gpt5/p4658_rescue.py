from p4658_screen import *
from p4658_predict import methods
def selected():
    rr=start58()
    rows=rr[376:]
    pairs=read(home58/'pairs.json')
    ix=np.array([p['index'] for p in pairs])
    indices=np.arange(len(rows)).reshape(2,-1,2)[:,ix].ravel()
    folder=home58/(s.tag[0]+'1')
    for k,h in read(folder/'done.json').items():assert sha(folder/k)==h
    # Keep the same padded width as the natural pass.
    x,last,_=tensors(rr)
    del x
    return [rows[i]for i in indices],indices,folder,last[376:][indices.tolist()]
def projection(v):
    basis=np.load(O57/(s.tag[0]+'3/bases.npz'))['0']
    return v-(v@basis)@basis.T
def readfield(folder,key,ix):
    return np.load(folder/(key+'.npy'),mmap_mode='r')[ix]
def patch(x,end,step):
    x[t.arange(len(x),device=C)[:,None],end[:,None]+t.arange(-1,1,device=C)]+=t.as_tensor(step,device=C,dtype=x.dtype).reshape(len(x),2,-1)
def roll(x,end):
    for k in range(14,40):
        s.fwd(x,k,40)
        if k%2==0:s.log('propagate B'+str(k),20+int((k-13)*78/26))
    z=arr(s.score(x,end))
    assert np.isfinite(z).all()
    return z
@t.no_grad()
def run():
    rows,ix,folder,last=selected()
    n=len(ix)//4
    writes=readfield(folder,'write',ix).reshape(2,n,2,-1).astype(float)
    r=projection(writes[:,:,1]-writes[:,:,0])
    D=(r-r[:,np.arange(n)^1])/2
    a=np.load(home58/(s.tag+'_forecast.npy'))[...,2]
    steps={'native':D*0,'erase':-D,'own25':-.75*D}
    for key,alpha in [('plus',1),('minus',-1),('quarter',.25),('negative',-.25),('half',.5)]:
        steps[key]=alpha*D[::-1]-D
    for name,alpha in zip(methods,a):
        steps[name]=alpha[...,None]*D[::-1]-D
    write(s.out/'spec.json',list(steps))
    x=t.tensor(readfield(folder,'in14',ix[1::2]),device=C).repeat(len(steps),1,1)
    end=last[1::2].repeat(len(steps))
    patch(x,end,np.stack(list(steps.values())))
    s.log('dose matrix',19)
    z=roll(x,end).reshape(len(steps),2,n,11)
    ref=np.load(folder/'scores.npy').reshape(-1,11)[ix[1::2]]
    err=float(abs(z[0].reshape(-1,11)-ref).max())
    assert err<.002,err
    np.save(s.out/'y.npy',z)
    write(s.out/'errors.json',dict(replay=err))
    s.log(str(err),99)
if __name__=='__main__':launch58(run)
