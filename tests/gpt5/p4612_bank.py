"""Natural competition measures and training-only targets."""
from p4612_base import *
from unittest.mock import patch
F=t.nn.functional
native=F.scaled_dot_product_attention
def panel(doc,ii,test,templates=(0,1)):
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    prefix=('Item' if test else 'Record')+'\nIndex\n'
    assert len(tok.encode(prefix).ids)==4
    rr=[]
    for j in templates:
        for pair in ii:
            for pos in [[1,7,4,10],[12,14,13,15]][j]:
                r=doc['rows'][16*pair+pos];txt=prefix+r['text']
                ids=tok.encode(txt).ids
                assert ids[4:]==r['ids']
                rr.append(dict(r,text=txt,ids=ids,start=4+r['start'],end=4+r['end'],pair=pair,template=j))
    return rr
def region(rr):
    p=t.arange(s.W,device='cuda')
    z=t.stack([(p>=r['start']).long()+(p>=r['end']).long() for r in rr])
    z[:,0]=-1
    return z
def factors():
    with np.load(R/'qg2/factors.npz') as f:return [t.from_numpy(f[k][:,0]).cuda()for k in ['a','b']]
def frozen():
    d=verify('train1')
    v=read(B/'lock.json')
    assert v['train']==sha(d/'done.json') and v['pred']==sha(B/'forecast.npz')
    return v
def get_x(rr):
    x,last=inputs([r['ids']for r in rr])
    return x,last,region(rr)
def instrument(l,x,last,loc,log,teacher=False):
    def track(q,k,v,**kw):
        assert kw['is_causal'] and kw['attn_mask'] is None
        a=q[t.arange(len(q)),:,last].unsqueeze(-2)
        z=(a@k.repeat_interleave(q.size(1)//k.size(1),1).transpose(-1,-2)).squeeze(-2)*kw['scale']
        z.masked_fill_(t.arange(s.W,device='cuda')>last[:,None,None],-t.inf)
        parts=[z.masked_fill(loc[:,None]!=i,-t.inf).logsumexp(-1)for i in range(3)]
        L=z[:,:,1:].logsumexp(-1);S=z[:,:,0]
        log.append(t.stack([*parts,L,S,(S-L).sigmoid()],-1).cpu())
        return native(q,k,v,**kw)
    with patch.object(F,'scaled_dot_product_attention',track):
        return s.tapped(l,x) if teacher else s.block(l,x)
@t.no_grad()
def run():
    test=sys.argv[3]=='test'
    if test:frozen()
    rr=panel(s.doc,range(32),test)
    write(s.out/'rows.json',rr)
    x,last,loc=get_x(rr);s.init_scores()
    inds=t.tensor([r['pair'] for r in rr],device='cuda')
    a,b=factors()
    # Static embeddings, no model response.
    embed=t.stack([s.pool(x,s.span(rr)),x[t.arange(len(x)),[r['start']for r in rr]],x[t.arange(len(x)),[r['end']-1 for r in rr]]],1)
    np.save(s.out/'e.npy',embed.cpu().numpy())
    for j in range(7):s.fwd(x,j)
    if test:np.save(s.out/'h7.npy',x.cpu().numpy())
    s.log('input',15)
    hist=[]
    for j in range(7,40):
        log=[]
        with s.layers(j)as L:
            if j==19:Y=t.empty(len(rr),3,s.W,s.H,device='cuda')
            for i,h in enumerate(x.split(24)):
                sl=slice(24*i,24*i+len(h))
                out=instrument(L[0],h,last[sl],loc[sl],log,j==19)
                if j==19:
                    z,u=out;pair=inds[sl]
                    Y[sl,0]=z;Y[sl,1:]=z[:,None]+(u[:,None]@a[pair].transpose(-1,-2))@b[pair]
                else:h.copy_(out)
            if j==19:
                x=Y.flatten(0,1);last=last.repeat_interleave(3);loc=loc.repeat_interleave(3,0);del Y
        hist.append(t.cat(log).numpy()[: :1 if j<=19 else 3])
        if j%2:s.log('B'+str(j),2*j+10)
    scores=s.score(x,last).reshape(2,32,4,3,11).cpu().numpy()
    z=np.stack(hist,axis=1).reshape(2,32,4,33,40,6)
    err=float(abs(np.logaddexp.reduce(z[...,:3],axis=-1)-z[...,3]).max())
    assert err<.002 and np.isfinite(z).all() and np.isfinite(scores).all()
    check=dict(identity=err)
    if not test:
        ids=read(U/'rep1/check.json')['pairs']
        cmp=np.load(U/'rep1/scores.npy')[0].reshape(2,24,2,3,11)
        check['replay']=float(abs(scores[:,ids,:2]-cmp).max())
        assert check['replay']<.001,check
    write(s.out/'check.json',check)
    np.savez(s.out/'obs.npz',scores=scores,att=z)
if __name__=='__main__':start(run)
