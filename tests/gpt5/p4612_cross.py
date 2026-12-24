"""Intervene solely on the nonfirst partition sum of attention."""
from p4612_bank import *
names=['base','whole','self','bg','name','post','saveBg','saveName','savePost','Q','K','Qbg','Qname','Qpost','Kbg','Kname','Kpost','restore']
g=len(names)
def cross(l,X,j,loc,diag):
    _,n,w,h=X.shape
    nt=1 if j<=19 else 3
    other=t.arange(n,device='cuda').view(-1,2,nt).flip(1).reshape(-1)
    def op(q,k,v,**kw):
        assert kw['attn_mask'] is None and kw['is_causal']
        y=native(q,k,v,**kw).view(g,n,*q.shape[1:])
        def exp(z):return z.view(g,n,*z.shape[1:]).repeat_interleave(q.size(1)//z.size(1),2)
        Q=q.view(g,n,*q.shape[1:])[:,:,:,1:];K=exp(k);V=exp(v)
        scores=(Q@K.transpose(-1,-2))*kw['scale']
        sc=scores[...,0]
        hide=t.ones(w-1,w-1,dtype=t.bool,device='cuda').triu(1)
        r=scores[...,1:].masked_fill(hide,-t.inf)
        ld=r.logsumexp(-1);p=(sc-ld).sigmoid()
        avg=r.softmax(-1)@V[:,:,:,1:]
        def group(z):
            return t.stack([z.masked_fill(loc[:,None,None,1:]!=i,-t.inf).logsumexp(-1)for i in range(3)],-1)
        groups=group(r)
        donor=groups[0,other]
        use=ld.clone()
        use[1]=ld[0,other]
        use[2]=groups[2].logsumexp(-1)
        # Swap one group only, or restore only one group to the undamaged trajectory.
        for b in range(3):
            a=groups[3+b].clone();a[...,b]=donor[...,b]
            use[3+b]=a.logsumexp(-1)
            a=donor.clone();a[...,b]=groups[0,...,b]
            use[6+b]=a.logsumexp(-1)
        J=[9,11,12,13,10,14,15,16]
        qa=Q[J];ka=K[J,:,:,1:]
        qa[:4]=Q[0,other]
        ka[4:]=K[0,other,:,1:]
        z=(qa@ka.transpose(-1,-2)*kw['scale']).masked_fill(hide,-t.inf)
        part=group(z)
        for offset in [0,4]:
            use[J[offset]]=z[offset].logsumexp(-1)
            for b in range(3):
                u=J[offset+1+b];a=groups[u].clone()
                a[...,b]=part[offset+1+b,...,b]
                use[u]=a.logsumexp(-1)
        use[17]=groups[0].logsumexp(-1)
        u=(sc-use).sigmoid()
        diag.append(t.stack([(ld-groups.logsumexp(-1)).abs().max(),(u[14]-p[14]).abs().max(),(p[0]-u[1]).abs().mean()]))
        y[1:,:,:,1:]+=(u[1:]-p[1:])[...,None]*(V[1:,:,:,:1]-avg[1:])
        return y.flatten(0,1)
    with patch.object(F,'scaled_dot_product_attention',op):
        if j==19:
            y,u=s.tapped(l,X.flatten(0,1))
            return y.view_as(X),u.view(g,n,w,-1)
        return s.block(l,X.flatten(0,1)).view_as(X)
@t.no_grad()
def run():
    frozen()
    d=verify('test1')
    rr=read(d/'rows.json');assert rr==panel(s.doc,range(32),True)
    ids=read(U/'rep1/check.json')['pairs']
    ix=[128*t+4*i+k for t in range(2) for i in ids for k in range(2)]
    x,last,loc=get_x(rr);s.init_scores()
    X=t.from_numpy(np.load(d/'h7.npy')[ix]).cuda()[None].repeat(g,1,1,1)
    loc=loc[ix];last=last[ix]
    assert t.equal(loc[::2],loc[1::2]) and t.equal(last[::2],last[1::2])
    a,b=factors();ii=t.tensor([rr[i]['pair']for i in ix],device='cuda')
    diag=[]
    write(s.out/'info.json',dict(arms=names,ids=ids,ix=ix,lock=sha(B/'lock.json')))
    for j in range(7,40):
        nt=1 if j<=19 else 3
        with s.layers(j)as L:
            if j==19:Y=t.empty((g,len(ix),3,s.W,s.H),device='cuda')
            for k,h in enumerate(X.split(4*nt,1)):
                sl=slice(k*4*nt,(k+1)*4*nt)
                out=cross(L[0],h,j,loc[sl],diag)
                if j==19:
                    z,u=out
                    pair=ii[sl]
                    Y[:,sl,0]=z;Y[:,sl,1:]=z[:,:,None]+(u[:,:,None]@a[pair].transpose(-1,-2))@b[pair]
                    del z,u
                else:h.copy_(out)
                del out
            if j==19:
                X=Y.flatten(1,2);del Y
                loc=loc.repeat_interleave(3,0)
        if j%2:s.log('B'+str(j),int(2.9*(j-6)))
    y=s.score(X.flatten(0,1),last.repeat_interleave(3).repeat(g)).view(g,2,24,2,3,11).cpu().numpy()
    ref=np.load(d/'obs.npz')['scores'][:,ids,:2]
    err=np.abs(y[[0,2,14,17]]-ref).max(axis=(1,2,3,4,5))
    dd=t.stack(diag).cpu().numpy()
    np.savez(s.out/'data.npz',scores=y,diag=dd)
    write(s.out/'check.json',dict(errors=err.tolist(),partition=float(dd[:,0].max())))
    assert err[0]<.001 and max(err)<.002 and dd[:,0].max()<.002 and np.isfinite(y).all()
if __name__=='__main__':start(run)
