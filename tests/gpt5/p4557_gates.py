"""Local same-block predictor and hs8 causal restoration. Frozen damaged trajectory never sees clean scores."""
from p4557_base import *
from p4556_internal import maskset
ARMS='F C actual dense pred256 active256 rotate256 oracle256 gateOnly upOnly'.split()
K=256
def nonlinear(layer,p):
    m=layer.mlp;h=layer.post_attention_layernorm(p)
    g=m.act_fn(m.gate_proj(h));u=m.up_proj(h);z=g*u
    return p+m.down_proj(z),g,u,z
def compute(t,net,layer,x,m,rot,other=None):
    q,k,v=net.qkv(layer,x,rot)
    p=x+project(masked_output(t,layer,q,k,v,m),layer)
    y,g,u,z=nonlinear(layer,p)
    if other is not None:
        alt=x+project(masked_output(t,layer,q,k,v,other),layer)
        _,ga,ua,za=nonlinear(layer,alt)
        return y,p,g,u,z,ga,ua,za
    return y,p,z
def estimate(t,layer,inputs,gold,loc,valid,ii):
    y,p,g0,u0,z0,ga,ua,za=inputs
    fy,fp,fz=gold
    def pick(h):return h[ii[:,None],loc].float()
    z=pick(z0);delta=pick(za)-z
    dg=(pick(ga)-pick(g0))*pick(u0);du=(pick(ua)-pick(u0))*pick(g0)
    def top(x):return x.abs().topk(K,-1).indices
    def keep(x,k):return t.zeros_like(x).scatter_(-1,k,x.gather(-1,k))
    pred=top(delta);active=top(z)
    sparse=keep(delta,pred);ctrl=keep(delta,active)
    rot=sparse.roll(z.shape[-1]//2,dims=-1)
    # No gold tensor participates in prediction, nomination, or rotated control.
    target=pick(fz)-z;oracle=top(target)
    a=keep(target,oracle)
    candidates=t.stack([delta,sparse,ctrl,rot,a,dg,du],1)
    out=layer.mlp.down_proj(candidates.bfloat16()).float()
    def norm(v):return v.square().sum(-1)
    # Equalize rotated displacement after down, token by token.
    out[:,3]*=(norm(out[:,1])/norm(out[:,3]).clamp_min(1.e-25)).sqrt()[...,None]
    real=pick(fy)-pick(fp)-pick(y)+pick(p)
    changes=t.cat([real[:,None],out],1)*valid[:,None,:,None]
    def energy(v):return (norm(v)*valid).sum(1)
    def overlap(k):
        mark=t.zeros_like(z).scatter_(-1,k,1.)
        return (mark.gather(-1,oracle).sum(-1)*valid).sum(1)
    # top set on the intervention-induced change in each product, skip invariant first tokens.
    raw=[valid.sum(1),overlap(pred),overlap(active),overlap((pred+z.shape[-1]//2)%z.shape[-1]),
         energy(target),energy(a),energy(keep(target,pred)),energy(keep(target,active)),energy(delta-target),
         energy(real),energy(out[:,0]-real),energy(out[:,1]-real),energy(out[:,2]-real),energy(out[:,3]-real),
         energy(out[:,4]-real),energy(out[:,5]-real),energy(out[:,6]-real),energy(out[:,1]),energy(out[:,3])]
    return changes,t.stack(raw,-1),pred,oracle
def execute(p,d):
    mat=doc();t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        chunks,m,rot=packed(t,net,old,mat['rows']);blocks=[]
        names=[s['code']for s in mat['subjects']]
        examples=[names.index(k)for k in ['CAVE8','LIPR','SIDI2','TRCE9','SACA8']]
        pickRows=[];probes=[]
        for j,(x,k,_)in enumerate(chunks):
            loc=k[:,4:5]+t.arange(10,device='cuda')
            valid=(loc>k[:,4:5])&(loc<=k[:,5:6])
            a=[i for i in range(8)if j*2+i//4 in examples]
            pickRows.extend([j*8+i for i in a])
            blocks.append([[x,x],positions(t,k,x.shape[1])[0],k,maskset(t,k,m)[1],loc,valid,None,a])
        del chunks
        rec=t.empty((8,len(blocks),8,19),device='cuda')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                ids=[]
                for j,r in enumerate(blocks):
                    states,name,k,block,loc,valid,acc,a0=r;w=name.shape[1]
                    if l<8:
                        f,c=[pad(t,v)for v in states]
                        cut=compute(t,net,layer,c,block,rot,m)
                        F=compute(t,net,layer,f,m,rot)
                        if j==0:require(t.equal(F[0],old.apply(layer,f,m,rot))and t.equal(cut[0],old.apply(layer,c,block,rot)),'natural gate path')
                        v,rec[l,j],pred,oracle=estimate(t,layer,cut,F,loc,valid,ii)
                        if a0:ids.append(t.stack([pred[a0,:,:32],oracle[a0,:,:32]],1).to(t.int16))
                        r[6]=v if acc is None else acc+v
                        r[0]=[x[:,:w].contiguous()for x in [F[0],cut[0]]]
                        continue
                    if l==8:
                        base=pad(t,states[1]);start=base[ii[:,None],loc].float()
                        for h in range(acc.shape[1]):
                            x=base.clone();x[ii[:,None],loc]=(start+acc[:,h]).bfloat16()
                            states.append(x[:,:w].contiguous())
                        r[6]=None
                    r[0]=[old.apply(layer,pad(t,x),m,rot)[:,:w].contiguous()for x in states]
                if l<8:probes.append(t.cat(ids,0).cpu().numpy())
                if l==15:res=gram(t,blocks,len(ARMS),mat)
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,r[2][:,-1]]for x in r[0]],1)for r in blocks])
        s=p56.score56(t,net,E,log).reshape(-1,2,2,len(ARMS),15)
        res.update(score=s,stats=rec.cpu().numpy(),probeRows=np.array(pickRows),units=np.stack(probes))
        log('saving',41,41);np.savez(d/'field.npz',**res)
        verify_geo(res,[(0,0),(1,5)])
        ref=p56.field('internal')['score']
        require(np.array_equal(s[...,:2,:],ref[...,[0,5],:]),'F and first scores')
        require(np.allclose(res['stats'][...,17],res['stats'][...,18],rtol=1.e-4,atol=1.e-6),'rotation magnitude')
        require(all(np.isfinite(v).all()for v in res.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,K=K,recipe="C removes all earlier-name keys at name queries B0..7; F native. At each block reopen normal attention only on current C input, no F history or activation to predict. Estimate current change in SiLU(gate)*up, use absolute top 256, comparison same K by C activity, rotate predicted set by half of hidden width and equalize its per-token post-projection norm, retrospective oracle uses actual top change. Full, gate-change times C up, up-change times C gate separately. Project candidate products with native down, accumulate FP32, add once to C at hs8 only on nonfirst name pieces, resume unmodified B8..39. Actual uses realized F-C MLP increments on name positions only. Baselines pseudo-noop first token excluded. B0 equals local equation by construction; B1..7 primary. Preserve top32 unit indices for five prespecified species; invalid slots ignored. No computational speed claim.",
    test="Require prior top overlap and downstream paired gains above active control in both panels, beat matched rotation, explicit natural contrast and hue recovery not just assignment. Negative G means greater distortion. Examine same/different and prefix form separately. Per-layer stats diagnostic, not confirmatory selection.")
    gpu(protocol('gates',spec,['gates'],[]),execute)
