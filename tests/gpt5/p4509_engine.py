"""P4509. Separate a fixed endpoint difference into two head writes and the remainder.
The B34 unit ranking is computed from weights alone before reading any products.
"""
from p4507_base import *
import p4506_terminal as tr
from pathlib import Path
NAMES=['free','pair','M','X','D_fixed','E_fixed','D','E','D28','D30','rotD','rotE','rotD_fixed','rotE_fixed',
       'rest_copy','rest_restore']+[k+'_'+s for k in ['one','k16','k128','k1024','norm128','random128','rot128','rot1'] for s in ['copy','restore']]
PINS=[1,2,15]+list(range(17,32,2))
# arm 2 will use the donor M on the untreated X and arm 3 the opposite.
PINS.remove(2)
def rank(t,net,layer,d):
    W=layer.mlp.down_proj.weight.float()
    lm=net.net.lm_head.weight
    Y=t.stack([lm[g].float().mean(0) for j,g in enumerate(net.hues) if j!=9])
    R=(Y-Y.mean(0))*net.net.model.norm.weight.float()[None,:]
    L=R@W
    scale=W.norm(dim=0).clamp_min(1e-12)
    strength=L.norm(dim=0)/scale
    s=strength.cpu().numpy();norm=scale.cpu().numpy()
    def order(v):
        i=np.argsort(-v,kind='stable')
        return i[i!=9998]
    top=order(s);by_norm=order(norm)
    rand=np.random.default_rng(4509).permutation(np.delete(np.arange(len(s)),9998))
    ix=[top[:k] for k in [1,16,128,1024]]+[by_norm[:128],rand[:128]]
    need(len(set(top))==len(s)-1 and len(top)>1024,'columns')
    np.savez(d/'rank.npz',projection=L.cpu().numpy(),norm=norm,strength=s,order=top,by_norm=by_norm,random=rand)
    return [t.tensor(i,device=W.device) for i in ix]
def intervene(t,layer,x,dirs,groups):
    # x comes from paired head pinning. D excludes subsequent responses in other
    # heads; E captures all remaining changes including roundoff.
    ml=layer.mlp;dtype=x.dtype
    base=x[:,0].float();dest=x[:,1].float()
    D=dirs[:,0]+dirs[:,1];E=dest-base-D
    raw=x[:,:32].clone()
    directions=t.stack([D,E,D,E,dirs[:,0],dirs[:,1],D.roll(1,1),E.roll(1,1),D.roll(1,1),E.roll(1,1)],1)
    x[:,4:14]=(base[:,None]+directions).to(dtype)
    x[:,3]=raw[:,1]
    mid=layer.post_attention_layernorm(x)
    g=ml.gate_proj(mid);u=ml.up_proj(mid);z=ml.act_fn(g)*u
    Z=z[:,:2].clone()
    record=(raw[:,:2].clone(),g[:,:2].clone(),u[:,:2].clone(),Z)
    pre=z[:,:32,9998].clone()
    # Duplicated endpoints must have identical inputs and pre-projection products.
    right=t.arange(14,32,device=x.device)%2
    need(t.equal(z[:,14:32],Z[:,right]) and t.equal(raw[:,14:32],raw[:,right]),'endpoint replicas')
    z[:,14:16]=Z.flip(1);z[:,14:16,9998]=Z[:,:,9998]
    # Both directions use the same column set on every prompt.
    for j,idx in enumerate(groups):
        a=16+2*j
        z[:,a:a+2,idx]=Z[:,:,idx].flip(1)
    M=ml.down_proj(z)
    M[:,2:4]=M[:,:2].flip(1)
    M[:,4:6]=M[:,0:1].clone()
    M[:,12:14]=M[:,0:1].clone()
    for b0,a in [(28,20),(30,16)]:
        diff=M[:,a:a+2].float()-M[:,:2].float()
        M[:,b0:b0+2]=(M[:,:2].float()+diff.roll(1,2)).to(dtype)
    need(t.equal(z[:,:32,9998],pre),'9998 changed in subset')
    out=x+M
    # RMS of delivered changes on the arm-specific manipulation boundary.
    r=t.arange(32,device=x.device)%2;r[:14]=0
    dose=(M[:,:32].float()-M[:,r].float()).square().sum(-1)
    dose[:,4:14]=(x[:,4:14].float()-base[:,None]).square().sum(-1)
    return out,(pre,dose),record
def pin(t,H,l,peer,W):
    i=HEAD[l]*128;sl=slice(i,i+128)
    delta=peer[:,sl].float()-H[:,0,sl].float()
    direct=delta@W[:,sl].float().T
    H[:,PINS,sl]=peer[:,None,sl].to(H.dtype)
    return direct
def replay(t,net,layer,Y,meta,cache,l,deltas,groups,fp):
    att=layer.self_attn;allh=[];vec=[]
    for i,((mask,rot),(k,v,peer)) in enumerate(zip(meta,cache)):
        y=Y[i*8:i*8+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1);z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        H=out.transpose(1,2).reshape(8,32,-1).contiguous()
        if peer is not None:vec.append(pin(t,H,l,peer,att.o_proj.weight))
        allh.append(H)
    if vec:deltas.append(t.cat(vec))
    x=Y+att.o_proj(t.cat(allh))
    def step(y,j):
        if l!=34:return y+layer.mlp(layer.post_attention_layernorm(y))
        v,data,_=intervene(t,layer,y,t.stack([a[j:j+len(y)] for a in deltas],1),groups)
        fp.append(data)
        return v
    return t.cat([step(y,j*80) for j,y in enumerate(x.split(80))])
@threadpool_limits.wrap(limits=3)
def trace(d,q,entry,quota):
    t,old,log=entry(d)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        need(net.G==5 and net.H==40,'architecture')
        peerid=t.arange(8,device='cuda')^2
        direct=[];direct32=[];groups=None
        for l in range(40):
            quota(d)
            if l==28:
                ends=[s[:,-1:].repeat(1,32,1) for s in states]
                Y=t.cat(ends).float().contiguous()
            cache=[];vec=[];detail=[];fp=[];fields=[];steps=[]
            with net.block(l) as layer:
                att=layer.self_attn
                if l==34:groups=rank(t,net,layer,d)
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:continue
                    KQ,K,V=net.qkv(layer,raw,rot)
                    h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,V)
                    peer=None
                    if l in HEAD:
                        base=t.nn.functional.scaled_dot_product_attention(KQ,K,V,attn_mask=mask,scale=att.scaling)[:,:,-1].reshape(8,5120)
                        need(t.equal(h[:,0],base),'head replay')
                        peer=base[peerid].contiguous()
                        vec.append(pin(t,h,l,peer,att.o_proj.weight))
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),peer))
                    x=tr.pack(t,ends[j])+att.o_proj(tr.pack(t,h))
                    if l==34:
                        ds=t.stack([v[8*j:8*j+8] for v in direct],1)
                        out,r,record=intervene(t,layer,x,ds,groups)
                        detail.append(r)
                        fields.append(tuple(old.bits(v) for v in record))
                    else:out=x+layer.mlp(layer.post_attention_layernorm(x))
                    if l<=34:steps.append(old.bits(t.stack([x[:,:2],out[:,:2]],1)))
                    ends[j]=out[:,:32].contiguous()
                    if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'baseline')
                if l>=28:
                    if vec:direct.append(t.cat(vec))
                    if steps:np.save(d/f'step{l}.npy',np.concatenate(steps))
                    if l==34:
                        for k,a in zip(['x','gate','up','product'],zip(*fields)):np.save(d/(k+'.npy'),np.concatenate(a))
                        fields.clear()
                        np.save(d/'direct.npy',t.stack(direct,1).cpu().numpy())
                        np.save(d/'direct32.npy',t.stack(direct32,1).cpu().numpy())
                    Y=replay(t,net,layer.float(),Y,meta,cache,l,direct32,groups,fp)
                    cache.clear();need(t.isfinite(Y).all(),'finite')
                    if l==34:
                        u,v=map(t.cat,zip(*detail));u1,v1=map(t.cat,zip(*fp))
                        np.save(d/'unit.npy',old.bits(u))
                        np.savez(d/'dose.npz',native=v.cpu().numpy(),tail32=v1.cpu().numpy(),unit32=u1.cpu().numpy())
                if l%4==0 or l>=23:log('B'+str(l),l+1,41)
        tr.finish(d,t,net,t.cat(ends),Y);log('done',41,41)
