"""Same-part, different-species terminal treatment. Transplant actual native MLP products."""
from p4506_base import *
import p4506_terminal as tr
U=9998
TYPES=['unit','wrong','rolled','rest','whole','rollwhole']
ARMS=['free','pair','adjacent','four']+[k+'_'+d for k in TYPES for d in ('copy','restore')]
LABELS=[x+'_'+y for x in ['original','peerE'] for y in ARMS]
PIN=[0,5,10,15]+[i%2*5 for i in range(12)]
def pin(t,H,l,reference):
    # Cross the same treatment with natural E and peer E. Keep exactly the
    # conditional head sources used in P4506 including at the FP32 boundary.
    h=HEAD[l]
    for j in range(2):
        bit=1<<(2*int(l==30)+j);r=slice((h+j)*128,(h+j+1)*128)
        ids=[i for i in range(32) if PIN[i%16]&bit]
        H[:,ids,r]=reference[:,None,r].to(H.dtype)
    return H
def transplant(t,ml,x,z):
    # x = B34 post-attention residual, z = product before down projection.
    # No target comes from a previously transplanted arm.
    n=x.shape[0];dt=z.dtype
    u=z[:,:32,U].clone()
    left=[b+d for b in [0,16] for k in TYPES for d in [0,1]]
    right=[i^1 for i in left]
    cols=[i for b in [0,16] for i in range(b+4,b+16)]
    ref=z[:,left]
    # All pre-intervention products of the duplicates must match their endpoint.
    same=(ref==z[:,cols]).all()
    del ref
    W=ml.down_proj.weight
    w=W[:,U].float()
    alt=W[:,U+1].float()
    alt=alt*(w.norm()/alt.norm())
    # Swap one, or equivalently copy the donor's entire complement with the
    # recipient's original U. These are actual product assignments before GEMM.
    for b in [0,16]:
        for d in [0,1]:
            i=b+4+d
            z[:,i,U]=u[:,b+1-d]
            i=b+10+d
            z[:,i]=z[:,b+1-d]
            z[:,i,U]=u[:,b+d]
    M=ml.down_proj(z)
    # Changes in output coordinates for matched wrong-column and rolled controls.
    for b in [0,16]:
        for d in [0,1]:
            a=b+d;c=a^1
            start=M[:,a].float();end=M[:,c].float()
            dz=(u[:,c].float()-u[:,a].float())[:,None]
            M[:,b+6+d]=(start+dz*alt).to(dt)
            M[:,b+8+d]=(start+dz*w.roll(1)).to(dt)
            M[:,b+12+d]=M[:,c]
            M[:,b+14+d]=(start+(end-start).roll(1,1)).to(dt)
    delta=M[:,cols].float()-M[:,left].float()
    post=(x[:,cols]+M[:,cols]).float()-(x[:,left]+M[:,left]).float()
    norm=t.stack((delta.square().sum(2),post.square().sum(2)),2)
    need(bool(same) and t.equal(x[:,cols],x[:,left]),'pre-treatment mismatch')
    return M,u,z[:,:32,U].clone(),norm
def forward(t,layer,x,l,save):
    ml=layer.mlp
    mid=layer.post_attention_layernorm(x)
    if l!=34:return x+ml(mid)
    z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
    m,pre,after,energy=transplant(t,ml,x,z)
    save.append((pre,after,energy))
    return x+m
def extend(t,net,layer,X,meta,cache,l,save):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v,reference)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1)
        z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        heads=out.transpose(1,2).reshape(8,32,-1).contiguous()
        if reference is not None:pin(t,heads,l,reference)
        keep.append(heads)
    y=X+att.o_proj(t.cat(keep))
    return t.cat([forward(t,layer,u,l,save) for u in y.split(80)])
def export(t,old,D,native,fp):
    a,b,c=[t.cat(s) for s in zip(*native)]
    x,y,z=[t.cat(s) for s in zip(*fp)]
    np.save(D/'unit.npy',old.bits(a))
    np.savez(D/'swap.npz',after=old.bits(b),fp=x.cpu().numpy(),fp_after=y.cpu().numpy(),
        native=c.cpu().numpy(),tail32=z.cpu().numpy())
