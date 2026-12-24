"""Donor factorial control after opening alias1. Keep recipient updates fixed."""
from p4612_alias import *
names=['base','true','wrong','frozenTrue','frozenWrong','oppositeTrue','oppositeWrong','deltaTrue','deltaWrong']
g=len(names)
def exchange(l,X,j,loc,pieces,summary):
    _,n,w,h=X.shape
    nt=1 if j<=19 else 3
    index=t.arange(n,device='cuda').reshape(-1,2,2,nt)
    donors=[index.flip(ax).flatten() for ax in [[2],[1],[1,2]]]
    def op(q,k,v,**kw):
        assert kw['is_causal'] and kw['attn_mask'] is None
        y=native(q,k,v,**kw).view(g,n,*q.shape[1:])
        def exp(z):return z.view(g,n,*z.shape[1:]).repeat_interleave(q.size(1)//z.size(1),2)
        K=exp(k);V=exp(v)
        z=(q.view(g,n,*q.shape[1:])[:,:,:,1:]@K.transpose(-1,-2))*kw['scale']
        r=z[...,1:].masked_fill(t.ones(w-1,w-1,dtype=t.bool,device='cuda').triu(1),-t.inf)
        avg=r.softmax(-1)@V[:,:,:,1:]
        sc=z[...,0];ld=r.logsumexp(-1)
        p=(sc-ld).sigmoid()
        name=(loc[:,None,None,1:]==1)
        m=r[0].masked_fill(~name,-t.inf).logsumexp(-1)
        b=r[0].masked_fill(name,-t.inf).logsumexp(-1)
        def suffix(a):
            return a.gather(2,pieces[:,1,None,None].expand(-1,q.size(1),1)).squeeze(-1)
        summary.append(t.stack([suffix(ld[0]),suffix(sc[0]),suffix(p[0]),suffix(m)],-1).cpu())
        use=ld.clone()
        valid=(loc[:,1:]==2)&(t.arange(w-1,device='cuda')<=pieces[:,1,None])
        for i,ix in enumerate(donors[1:]):
            align=t.arange(w-1,device='cuda')+(pieces[ix,0]-pieces[:,0])[:,None]
            a=ld[0,ix].gather(2,align.clamp(0,w-2)[:,None,:].expand(-1,q.size(1),-1))
            fixed=a.view(-1,nt,*a.shape[1:])[:,0:1].expand(-1,nt,-1,-1).reshape_as(a)
            opidx=[0] if nt==1 else [0,2,1]
            opposite=a.view(-1,nt,*a.shape[1:])[:,opidx].reshape_as(a)
            for arm,val in [(1,a),(3,fixed),(5,opposite),(7,ld[0]+(a-fixed))]:
                use[i+arm]=val
        new=t.where(valid[:,None],(sc-use).sigmoid(),p)
        y[1:,:,:,1:]+=(new[1:]-p[1:])[...,None]*(V[1:,:,:,:1]-avg[1:])
        return y.flatten(0,1)
    with patch.object(F,'scaled_dot_product_attention',op):
        if j==19:
            y,u=s.tapped(l,X.flatten(0,1))
            return y.view_as(X),u.view(g,n,w,-1)
        return s.block(l,X.flatten(0,1)).view_as(X)
@t.no_grad()
def run():
    frozen()
    doc=read(A/'panel.json');ii=[]
    for i,pa in enumerate(doc['pairs']):
        if all(len(pa['ab'][0]['token'][k])==len(pa['ab'][1]['token'][k])for k in [0,1]):ii.append(i)
    assert len(ii)==42
    rr=panel(doc,ii,True,(1,))
    assert len({tuple(r['ids'][r['end']:]) for r in rr})==len({r['start']for r in rr})==1
    write(s.out/'rows.json',rr)
    x,last,loc=get_x(rr);s.init_scores()
    a,b,err=prior(doc,ii)
    s.log('factor check',5)
    pieces=t.tensor([[r['end']-r['start'],len(r['ids'])-2]for r in rr],device='cuda')
    for j in range(7):s.fwd(x,j)
    X=x[None].repeat(g,1,1,1);hist=[]
    for j in range(7,40):
        nt=1 if j<=19 else 3
        summary=[]
        with s.layers(j)as L:
            if j==19:Y=t.empty((g,len(rr),3,s.W,s.H),device='cuda')
            for k,h in enumerate(X.split(8*nt,1)):
                sl=slice(k*8*nt,(k+1)*8*nt)
                out=exchange(L[0],h,j,loc[sl],pieces[sl],summary)
                if j==19:
                    z,u=out
                    pair=t.arange(k*8,(k+1)*8,device='cuda')//4
                    Y[:,sl,0]=z;Y[:,sl,1:]=z[:,:,None]+(u[:,:,None]@a[pair].transpose(-1,-2))@b[pair]
                    del z,u
                else:h.copy_(out)
                del out
            if j==19:
                X=Y.flatten(1,2);del Y
                loc=loc.repeat_interleave(3,0);pieces=pieces.repeat_interleave(3,0)
        hist.append(t.cat(summary).numpy()[::nt])
        if j%2:s.log('B'+str(j),8+int(2.65*(j-6)))
    y=s.score(X.flatten(0,1),last.repeat_interleave(3).repeat(g)).view(g,len(ii),2,2,3,11).cpu().numpy()
    ref=np.load(verify('alias1')/'data.npz')['scores']
    diff=float(abs(y[:3]-ref[[0,3,4]]).max())
    np.save(s.out/'scores.npy',y)
    write(s.out/'check.json',dict(pairs=ii,names=names,errors=err,replay=diff))
    assert diff<.002 and np.isfinite(y).all()
if __name__=='__main__':start(run)
