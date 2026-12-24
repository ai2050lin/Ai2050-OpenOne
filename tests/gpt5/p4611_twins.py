"""Paired healthy recipients with identical prefix and suffix tokens and distances."""
from p4611_glm import *
from p4611_forecast import batch
names=['base','self','pre','name','post','all','score','den']
g=len(names)
def exchange(l,X,j,region,diag):
    _,n,w,h=X.shape
    nt=1 if j<=19 else 3
    twin=t.arange(n,device='cuda')
    twin=twin.view(-1,2,nt).flip(1).reshape(-1)
    def op(q,k,v,**kw):
        assert kw['attn_mask'] is None and kw['is_causal']
        y=native(q,k,v,**kw).reshape(g,n,*q.shape[1:])
        def expand(z):
            return z.view(g,n,*z.shape[1:]).repeat_interleave(q.size(1)//z.size(1),dim=2)
        K=expand(k);V=expand(v)
        z=q.view(g,n,*q.shape[1:])[:,:,:,1:]@K.transpose(-2,-1)*kw['scale']
        r=z[...,1:].masked_fill(t.ones(w-1,w-1,dtype=t.bool,device='cuda').triu(1),-t.inf)
        rem=r.softmax(-1)@V[:,:,:,1:]
        sc=z[...,0];ld=r.logsumexp(-1);p=(sc-ld).sigmoid()
        donor=p[0,twin]
        use=p.clone()
        for i in range(3):
            use[2+i]=t.where(region[:,None,1:]==i,donor,p[2+i])
        use[5]=donor
        use[6]=(sc[0,twin]-ld[6]).sigmoid()
        use[7]=(sc[7]-ld[0,twin]).sigmoid()
        delta=(use-p).unsqueeze(-1)*(V[:,:,:,:1]-rem)
        y[1:,:,:,1:]+=delta[1:]
        y[1,:,:,1:]=rem[1]+p[1,...,None]*(V[1,:,:,:1]-rem[1])
        diag.append(t.stack([(d[0,:,:,0]-d[0,twin,:,0]).abs().max()for d in (K,V)]))
        return y.flatten(0,1)
    with patch.object(F,'scaled_dot_product_attention',op):
        if j==19:
            z,u=s.tapped(l,X.flatten(0,1))
            return z.view_as(X),u.view(g,n,w,-1)
        return s.block(l,X.flatten(0,1)).view_as(X)
@t.no_grad()
def run():
    assert s.tag=='qwen'
    d=verify('early1'); rr=batch()[-64:]
    ii=[]
    for i in range(0,64,2):
        a,b=rr[i:i+2]
        if (a['start'],a['end'])==(b['start'],b['end'])and a['ids'][:a['start']]==b['ids'][:b['start']]and a['ids'][a['end']:]==b['ids'][b['end']:]:ii.extend([i,i+1])
    assert len(ii)==48
    saved=read(d/'rows.json')[-64:]
    assert rr==saved
    x,last=inputs([r['ids']for r in rr])
    s.init_scores()
    with np.load(R/'qg2/factors.npz')as f:
        a=t.from_numpy(f['a'][:,0]).cuda();b=t.from_numpy(f['b'][:,0]).cuda()
    X=t.from_numpy(np.load(d/'h7.npy')[0,ii]).cuda()[None].repeat(g,1,1,1)
    p=t.arange(s.W,device='cuda')
    region=t.stack([(p>=rr[i]['start']).long()+(p>=rr[i]['end']).long()for i in ii])
    diag=[]
    for j in range(7,40):
        nt=1 if j<=19 else 3
        with s.layers(j)as L:
            if j==19:Y=t.empty((g,len(ii),3,s.W,s.H),device='cuda')
            for k,h in enumerate(X.split(4*nt,1)):
                sl=slice(k*4*nt,(k+1)*4*nt)
                out=exchange(L[0],h,j,region[sl],diag)
                if j==19:
                    z,u=out
                    pair=t.tensor(ii[sl],device='cuda')//2
                    Y[:,sl,0]=z;Y[:,sl,1:]=z[:,:,None]+(u[:,:,None]@a[pair].transpose(-1,-2))@b[pair]
                    del z,u
                else:h.copy_(out)
                del out
            if j==19:
                X=Y.flatten(1,2);del Y
                region=region.repeat_interleave(3,0)
        if j%2:s.log('B'+str(j),int(2.9*(j-6)))
    y=s.score(X.flatten(0,1),last[ii].repeat_interleave(3).repeat(g)).view(g,24,2,3,11).cpu().numpy()
    err=np.abs(y[:3]-y[:1]).max(axis=(1,2,3,4))
    diff=t.stack(diag).amax(0).cpu().tolist()
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(names=names,pairs=[i//2 for i in ii[::2]],errors=err.tolist(),KV=diff))
    assert max(err)<.002 and max(diff)<.002 and np.isfinite(y).all()
if __name__=='__main__':start(run)
