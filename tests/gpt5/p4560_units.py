"""Clamp 256 units of the final name piece. Let every later position evolve; compare two directions."""
from p4560_kernel import *
ARMS='native full own alternate wrong focus prior learned'.split()
def pick(t,training,fold,alt,wrong,z):
    # z: [1336,F/E,dff]. Compute common and cross-name selection without ground truth labels.
    delta=z[:,0].float()-z[:,1].float()
    v=delta.reshape(334,4,-1).transpose(0,1)
    shape=v.shape
    def flat(x):return x.transpose(0,1).reshape(delta.shape)
    def top(x):return x.abs().topk(256,dim=-1).indices
    x=t.nn.functional.normalize(v,dim=-1)
    K=(x@x.transpose(1,2)).cpu().numpy().astype(float)
    w=t.tensor(np.stack([ridge(K[j^2],fold)for j in range(4)]),device='cuda',dtype=t.float32)
    prediction=flat(w@v)
    average=flat(training@v.abs())
    own=top(delta)
    ids=t.stack([own,own[alt],own[wrong],own[alt^3],top(average),top(prediction)],1)
    # alt^3 = i^1, same form, opposite frame
    mask=t.zeros((len(z),8,z.shape[-1]),device='cuda',dtype=t.bool)
    mask[:,1]=True;mask[:,2:].scatter_(-1,ids,True)
    energy=(mask*delta[:,None].square()).sum(-1)
    cover=(mask&mask[:,2:3]).sum(-1)
    pred=t.stack([delta.square().sum(-1),(prediction-delta).square().sum(-1),prediction.square().sum(-1)],1)
    return mask,ids,energy,cover,pred
def apply8(t,net,layer,tail,angle,loc,ii,ctx,legal,clamp):
    # 8 packed branches, each individual query uses the original chronological K/V mask.
    x=tail.reshape(8,64,5120)
    q,ks,vs=net.qkv(layer,x,angle)
    def split(v):return v.reshape(8,40,8,8,128).transpose(1,2)
    def update(old,new):
        y=old.transpose(1,2)[:,None].expand(-1,8,-1,-1,-1).contiguous()
        y[ii[:,None,None],ii[None,:,None],loc[:,None,:]]=split(new).transpose(2,3)
        return y.flatten(0,1).transpose(1,2)
    K=update(ctx[0],ks);V=update(ctx[1],vs)
    Q=split(q).transpose(2,3).contiguous().transpose(2,3).flatten(0,1)
    out=masked_output(t,layer,Q,K,V,legal)
    p=x+layer.self_attn.o_proj(out.transpose(1,2).reshape(8,64,5120))
    if clamp is None:y=p+layer.mlp(layer.post_attention_layernorm(p))
    else:
        mlp=layer.mlp;h=layer.post_attention_layernorm(p)
        z=mlp.act_fn(mlp.gate_proj(h))*mlp.up_proj(h)
        mask,target=clamp
        z[:,::8]=t.where(mask,target[:,None],z[:,::8])
        y=p+mlp.down_proj(z)
    return y.view(8,8,8,5120)
def run(p,d):
    a,rows,_=bank();n=len(rows);k=field('kernel')
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows);blocks=[]
        states=np.load(D/'early/local/state8.npy',mmap_mode='r')
        for j,(x,key,_)in enumerate(batches):
            h=thaw(t,np.array(states[j*8:j*8+8]));loc=key[:,5:6]+ii
            angle=tuple(a[ii[:,None],loc].repeat(1,8,1)for a in rot)
            legal=(t.arange(64,device='cuda')[None,None,None,:]<=loc[:,None,:,None]).repeat_interleave(8,0)
            tails=[h[ii[:,None],side,loc][:,None].expand(-1,8,-1,-1)for side in [0,1]]
            blocks.append([[h[:,b,:x.shape[1]]for b in [0,1]],key,loc,angle,legal,tails])
        del states,batches
        wrong=t.tensor((k['wrong'][:,None]*4+np.arange(4)).ravel(),device='cuda')^2
        alt=t.arange(n,device='cuda')^2
        training=t.tensor(k['w'][0],device='cuda')
        replay=t.zeros((32,len(blocks),2),device='cuda',dtype=t.int32)
        e=[];c=[];pre=[];ids=[]
        log('prepared',1,33)
        for l in range(8,40):
            if l<20:
                z=thaw(t,np.load(D/'early/local'/('z'+str(l)+'.npy')))
                mask,J,E,C,P=pick(t,training,k['fold'],alt,wrong,z)
                ids.append(J.short().cpu().numpy());e.append(E.cpu().numpy());c.append(C.short().cpu().numpy());pre.append(P.cpu().numpy())
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    h,key,loc,angle,legal,tails=r;sl=slice(j*8,j*8+8)
                    for b in range(2):
                        width=h[b].shape[1];x=pad(t,h[b]);q,K,V=net.qkv(layer,x,rot)
                        at=masked_output(t,layer,q,K,V,m)
                        y=x+project(at,layer)
                        mlp=layer.mlp;v=layer.post_attention_layernorm(y)
                        raw=mlp.act_fn(mlp.gate_proj(v))*mlp.up_proj(v)
                        if l<20:require(t.equal(raw[ii,key[:,5]],z[sl,b]),'gates')
                        h[b]=(y+mlp.down_proj(raw))[:,:width].contiguous()
                        clamp=(mask[sl],z[sl,1-b]) if l<20 else None
                        tails[b]=apply8(t,net,layer,tails[b],angle,loc,ii,(K,V),legal,clamp)
                        replay[l-8,j,b]=(tails[b][:,0]!=h[b][ii[:,None],loc]).sum()
                log('B'+str(l),l-7,33);require(not replay[l-8].any().item(),'replay')
        H=t.cat([t.stack([q[:,:,-1]for q in r[5]],1)for r in blocks])
        s=p56.score56(t,net,H.flatten(1,2),log).reshape(n,2,8,15)
        out=dict(score=s,replay=replay.cpu().numpy(),ids=np.stack(ids),energy=np.stack(e),cover=np.stack(c),pred=np.stack(pre))
        log('saving',33,33);np.savez(d/'field.npz',**out)
        require(np.array_equal(s[:,:,0],baseline())and all(np.isfinite(v).all()for v in out.values()),'baseline')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,budgetMiB=256,arms=ARMS,
       method='B8..19 only last name token. In each block clamp selected post-gate product entries to opposite F or E for same input. All other units and suffix evolve. Positive control all 17408. Each selector 256: own |F-E| oracle, opposite-form same focus, wrong same-color owner alternate, own opposite focus, family-held-out average absolute change or predicted by KRR from opposite-name same-layer changes. No ID or gold in learned selector. Teachers supply values, mask transfer only. Equal counts, unequal energies. Index both directions for CRNI, JAOF and full roster. Bit-replay all 8 slots, verify gate cache.',
       decision='Require full and self control, positive G to opposite for both directions in same-color F-perfect contrast. True alternate masks over wrong, learned over shared prior, focus measured by frame difference. 95% whole-family paired bounds, separately both forms. Record squared product energy and coverage. No extrapolation to all word pieces, no unique unit causal claim.')
    gpu(protocol('units',spec,['units','kernel'],['kernel','early']),run)
