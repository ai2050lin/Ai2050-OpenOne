"""Paired natural and blocked references inside each layer. Never modify the source query."""
from p4611_forecast import *
from unittest.mock import patch
F=t.nn.functional
native=F.scaled_dot_product_attention
arms=['base','ko','K','V','KV','reverse','mass','massV','score','early','late','pre','name','post','zeroV','ban']
g=len(arms)
def readblock(l,X,j,where,log):
    _,n,w,h=X.shape
    calls=[]
    def op(q,k,v,**kw):
        assert kw['is_causal'] and kw['attn_mask'] is None
        calls.append(1)
        def group(z):return z.reshape(g,n,*z.shape[1:])
        clean=group(native(q,k,v,**kw))
        Q=group(q);K=group(k).clone();V=group(v).clone()
        sel=[2,4,9 if j<=19 else 10,11,12,13]
        K[sel,:,:,0]=K[0,:,:,0]
        V[[3,7]+sel[1:],:,:,0]=V[0,:,:,0]
        K[5,:,:,0]=K[1,:,:,0]
        V[5,:,:,0]=V[1,:,:,0]
        V[14,:,:,0]=0
        y=group(native(q,K.flatten(0,1),V.flatten(0,1),**kw))
        y[:,:,:,0]=clean[:,:,:,0]
        region=where[:,None,:,None]
        for i in [11,12,13]:
            y[i]=t.where(region==(i-11),y[i],clean[i])
        # Condition on all non-source positions. Only 1..W-1 have a nonempty remainder.
        ix=[0,1,6,7,8,15]
        def heads(z):return z[ix].repeat_interleave(q.size(1)//z.size(2),2)
        keys=heads(K);values=heads(V)
        raw=(Q[ix,:,:,1:]@keys.transpose(-1,-2))*kw['scale']
        rest=raw[...,1:].masked_fill(t.ones(w-1,w-1,dtype=t.bool,device='cuda').triu(1),-t.inf)
        den=rest.logsumexp(-1,keepdim=True)
        other=rest.softmax(-1)@values[:,:,:,1:]
        score=raw[...,:1]
        prob=(score-den).sigmoid()
        diff=values[:,:,:,:1]-other
        log.append(t.stack([prob[:2,...,0],score[:2,...,0],diff[:2].norm(dim=-1)],-1).detach().cpu())
        check=(other[:2]+prob[:2]*diff[:2]-clean[:2,:,:,1:]).abs().max()
        checks.append(check)
        y[6,:,:,1:]=other[2]+prob[0]*diff[2]
        y[7,:,:,1:]=other[3]+prob[0]*diff[3]
        y[8,:,:,1:]=other[4]+(score[0]-den[4]).sigmoid()*diff[4]
        y[15,:,:,1:]=other[5]
        return y.flatten(0,1)
    with patch.object(F,'scaled_dot_product_attention',op):
        if j==19:
            a,u=s.tapped(l,X.flatten(0,1))
            out=(a.view_as(X),u.view(g,n,w,-1))
        else:out=s.block(l,X.flatten(0,1)).view_as(X)
    assert len(calls)==1
    return out
checks=[]
@t.no_grad()
def run():
    assert s.tag=='qwen'
    d=verify(sys.argv[3]);lock=read(d/'freeze.json')
    assert lock['pred']==sha(d/'prediction.npz') and lock['code']==sha(Path(__file__).with_name('p4611_forecast.py'))
    rr=read(d/'rows.json')[-64:];assert rr==batch()[-64:]
    x,last=inputs([r['ids']for r in rr]);s.init_scores()
    w=s.W
    src=R/'qg2/factors.npz'
    assert sha(src)==read(R/'qg2/receipt.json')['factors']
    with np.load(src) as f:
        a=t.from_numpy(f['a'][:,0]).cuda();b=t.from_numpy(f['b'][:,0]).cuda()
    write(s.out/'inputs.json',dict(arms=arms,lock=sha(d/'freeze.json'),factors=sha(src),W=w))
    init=t.from_numpy(np.load(d/'h7.npy')).cuda()
    X=init[[0,1,1,1,1,0,1,1,1,1,1,1,1,1,0,0]]
    p=t.arange(w,device='cuda')
    where=t.stack([(p>=r['start']).long()+(p>=r['end']).long() for r in rr])
    where[:,0]=-1
    check=x[:8].clone()
    for j in range(7):
        with s.layers(j)as L:check=s.block(L[0],check)
    initerr=float((check-init[0,:8]).abs().max())
    s.log('replay',8)
    history=[]
    for j in range(7,40):
        log=[]
        with s.layers(j)as L:
            l=L[0];check=s.block(l,check)
            if j==19:Y=t.empty((g,64,3,w,s.H),device='cuda')
            for i,h in enumerate(X.split(4,1)):
                sl=slice(i*4,i*4+4)
                out=readblock(l,h,j,where[sl],log)
                if j==19:
                    z,u=out
                    pair=t.arange(i*4,i*4+4,device='cuda')//2
                    delta=(u[:,:,None]@a[pair].transpose(-1,-2))@b[pair]
                    Y[:,sl,0]=z;Y[:,sl,1:]=z[:,:,None]+delta
                    del z,u,delta
                else:h.copy_(out)
                del out
            if j==19:
                X=Y.flatten(1,2);del Y
                where=where.repeat_interleave(3,dim=0)
            history.append(t.cat(log,1).numpy())
        if j%2 or j==20:s.log('B'+str(j),8+int((j-6)*2.6))
    scores=s.score(X.flatten(0,1),last.repeat_interleave(3).repeat(g)).view(g,32,2,3,11).cpu().numpy()
    replay=s.score(check,last[:8]).cpu().numpy()
    np.savez(s.out/'all.npz',scores=scores,before=np.stack(history[:13]),after=np.stack(history[13:]),replay=replay)
    errors=[float(abs(replay-scores[0,:4,:,0].reshape(8,11)).max()),float(abs(scores[4]-scores[0]).max()),float(abs(scores[5]-scores[1]).max()),float(t.stack(checks).max())]
    write(s.out/'check.json',dict(h7=initerr,errors=errors))
    print(errors)
    assert errors[0]<.001 and max(errors)<.002 and np.isfinite(scores).all()
if __name__=='__main__':start(run)
