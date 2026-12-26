from p4623_predict import *
def layer_forward(out,last,n,core,v):
    t.cuda.empty_cache()
    x=out.flatten(0,1).cuda()
    for j in range(20,40):
        s.fwd(x,j,36)
        s.log('full B%d'%j,20+int(3.9*(j-19)))
    lc=last.flatten()
    a=s.score(x,lc).cpu().numpy().reshape(n,-1,13)
    if core:
        head,lab=namehead(v)
        u=x.view(n,-1,s.W,s.H)[:,:60].view(n,3,20,s.W,s.H)[:,:,:8].reshape(-1,s.W,s.H)
        l=last[:,:60].view(n,3,20)[:,:,:8].reshape(-1)
        raw=head(u,l).view(n,3,8,-1).cpu().numpy()
        names=np.take_along_axis(raw,lab[:,None],-1)
    else:names=np.empty(0)
    return a,names
@t.no_grad()
def run():
    core=sys.argv[3]=='core'
    assert core or sys.argv[3]=='guard'
    p=checked23('predict1')
    assert read(s.out/'plan.json')['start']>(p/'progress.log').read_text().splitlines()[-1][:19]
    f=np.load(p/'forecast.npz');w=f['W']
    d=t.from_numpy(np.load(p/'grad.npy')).cuda()
    v,n,h,last,A=loaded()
    T,x=tap(h)
    T=T.view(n,32,s.W,-1);x=x.view(n,32,s.W,-1);last=last.view(n,32)
    q=np.arange(20)if core else np.arange(20,32)
    # core includes held flowers at both templates, then q13 small perturbation.
    sel=np.r_[np.arange(12,20),np.arange(12,16)]if core else q
    order=np.r_[np.tile(q,3),np.tile(sel,16)]
    out=t.empty((n,len(order),s.W,s.H),device='cpu')
    norms=np.zeros((n,2,4,2,3));direction=[]
    for z in range(n):
        a=link(A[z],T[z,:4])
        offset=F.linear(T[z],a)
        clean=t.stack([x[z],x[z]+offset,x[z]-offset])
        out[z,:len(q)*3].copy_(clean[:,q].flatten(0,1))
        parts=[];update=[]
        for m,j,r in np.ndindex(2,4,2):
            c=w[z,m,j,r]
            nz=np.flatnonzero(c)
            assert all(k%8<2 for k in nz)
            dy=d[z,nz]*t.as_tensor(c[nz],device='cuda',dtype=t.float32)[:,None,None]
            b=link(dy,T[z,8+nz%8])
            sign=[0,1,-1,1][j]
            norms[z,m,j,r]=[float(b.double().norm()),float((b+sign*a).double().norm()),float((a*b).sum(dtype=t.float64))]
            if j==1:update.append(b)
            if j==3:direction.append(float((update[2*m+r]*b).sum(dtype=t.float64))/.64)
            delta=F.linear(T[z,sel],b)
            if core:delta[8:]*=.1
            parts.append(clean[[0,1,2,1][j],sel]+delta)
        out[z,len(q)*3:].copy_(t.cat(parts))
        del parts,update,b,a,dy,delta,clean,offset
        if z%4==0:s.log('edit '+str(z),3+int(z*16/n))
    err=float(abs(norms[...,0]-.8).max());print('norm',err);assert err<.002
    del A,T,d,x,h
    vals,names=layer_forward(out,last[:,order],n,core,v)
    base=vals[:,:len(q)*3].reshape(n,3,len(q),13)
    edits=vals[:,len(q)*3:].reshape(n,2,4,2,len(sel),13)
    if core:
        replay=float(abs(base[:,:,8:16]-f['y']).max());assert replay<.002
    else:
        oth=np.load(checked23('core1')/'out.npz')
        replay=float(abs(oth['norms']-norms).max());assert replay<.002
    print('replay',replay)
    assert np.isfinite(vals).all()and np.isfinite(names).all()
    np.savez(s.out/'out.npz',base=base,edits=edits,names=names,norms=norms,direction=np.reshape(direction,(n,2,2)))
    write(s.out/'audit.json',dict(norm=err,replay=replay,forecast=sha(p/'forecast.npz')))
if __name__=='__main__':start23(run)
