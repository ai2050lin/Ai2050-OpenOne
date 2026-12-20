"""Natural questions. All rows are indexed by the plant supplying the full prefix.
Only the answer-position state is replaced. H pinning uses an actual peer head,
not a second forward on an inconsistent prefix or an assumed attention map.
"""
from p4506_base import *
CUTS=[0,4,8,12,16,19,21,22,24,28]
PINS=[(28,6),(28,7),(30,5),(30,6)]
NAMES=['start'+str(k) for k in CUTS]+['matched'+str(i) for i in range(4)]+['otherName','otherSpeciesName']+['mask'+str(i) for i in range(16)]
START=CUTS+[23]*22
SOURCE=[2]*14+[1,3]+[2]*16
def intervene(t,heads,natural,W,l,measure):
    # [batch,arm,5120]. Mask bit 1 restores the peer signal, bit 0 recomputes it.
    w=W.float()
    for i,(layer,h) in enumerate(PINS):
        if l!=layer:continue
        g=PINS[i^1][1]
        sl=slice(128*h,128*(h+1));other=slice(128*g,128*(g+1))
        # Compare each pin with a displacement in its neighbour's natural
        # direction matched in residual space, after O, before BF16 rounding.
        arm=10+i
        def delta(s):return natural[:,s].float()-heads[:,arm,s].float()
        def norm(v,s):return (v@w[:,s].T).norm(dim=1)
        a=norm(delta(sl),sl);u=delta(other);b=norm(u,other)
        scale=a/b.clamp(min=1.e-12)
        v=heads[:,arm,other].float().clone()
        heads[:,arm,other]=v+u*scale[:,None]
        actual=norm(heads[:,arm,other].float()-v,other)
        measure.append(t.stack([a,b,scale,actual],1))
        ids=[16+m for m in range(16) if m&(1<<i)]
        heads[:,ids,sl]=natural[:,None,sl]
    return heads
def extend(t,net,layer,X,meta,cache,l,check):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v,pin)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        z=q0@k.transpose(-2,-1)
        z[:,:,:,-1]=(q0*k0).sum(-1)
        z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
        out=z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        heads=out.transpose(1,2).reshape(8,32,-1).contiguous()
        if pin is not None:intervene(t,heads,pin,att.o_proj.weight,l,check)
        keep.append(heads)
    y=X+att.o_proj(t.cat(keep))
    return t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in y.split(80)])
def finish(D,t,net,native,X):
    raw=live.base.util.logits(t,net,native.contiguous())
    ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
    weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
    z=norm(X.float())@weights.T
    tail=t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
    np.savez(D/'scores.npz',native=raw,tail32=tail)
def pack(t,x):return t.nn.functional.pad(x.contiguous(),(0,0,0,32))
def step(t,layer,Y,H,L,unit):
    h=pack(t,Y)+layer.self_attn.o_proj(pack(t,H))
    m=layer.post_attention_layernorm(h);ml=layer.mlp
    if L==34:
        z=ml.act_fn(ml.gate_proj(m))*ml.up_proj(m)
        unit.append(z[:,:32,9998].contiguous());M=ml.down_proj(z)
    else:M=ml(m)
    return (h+M)[:,:32].contiguous()
def terminal(t,net,layer,Y,rot):
    last=net.qkv(layer,pack(t,Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
    return [x[:,:,:32].permute(2,0,1,3) for x in last]
def attend(t,att,mask,q1,k1,v1,K,V,change=None):
    pieces=[]
    for beg in range(0,32,6):
        end=min(32,beg+6);size=end-beg;cut=slice(beg,end)
        a=K[None].repeat(size,1,1,1,1);v=V[None].repeat(size,1,1,1,1)
        if change is not None:change(cut,a,v)
        a[:,:,:,-1]=k1[cut];v[:,:,:,-1]=v1[cut]
        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
        del a,v,qx,o
    return t.cat(pieces).transpose(0,1).contiguous()
def init06(t,old,q,rows):
    net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
    states=[];meta=[]
    for i in range(0,N,8):
        need(len({r['ids'][-1] for r in rows[i:i+8]})==1,'last token')
        x,mask,rot,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
    return net,states,meta
@threadpool_limits.wrap(limits=3)
def trace(D,q):
    rows=testrows(q);lengths(q)
    t,old,log=runner06(D)
    need(len(NAMES)==len(SOURCE)==len(START)==32,'spec')
    np.save(D/'sources.npy',np.array([START,SOURCE]))
    with t.inference_mode():
        net,states,meta=init06(t,old,q,rows)
        ends=[x[:,-1:].repeat(1,32,1) for x in states]
        idx=t.arange(8,device='cuda')
        maskpeer=idx^2
        scales={}
        for l in range(40):
            live.disk(D);cache=[];unit=[];bn=[];fp=[]
            reset=[a for a in range(32) if START[a]==l]
            if reset:
                donor=idx[:,None]^t.tensor([SOURCE[a] for a in reset],device='cuda')
                for a,x in zip(ends,states):a[:,reset]=x[donor,-1]
            if l==28:X=t.cat(ends).float().contiguous()
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Q,K,V=net.qkv(layer,raw,rot)
                    H=attend(t,att,mask,*terminal(t,net,layer,Y,rot),K,V)
                    pin=None
                    if l in HEAD:
                        a=t.nn.functional.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=att.scaling)
                        natural=a[:,:,-1].reshape(8,5120)
                        need(t.equal(H[:,0],natural),'natural head')
                        pin=natural[maskpeer].contiguous()
                        intervene(t,H,pin,att.o_proj.weight,l,bn)
                        del a
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    ends[j]=step(t,layer,Y,H,l,unit)
                    if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural replay')
                if l==34:np.save(D/'unit.npy',old.bits(t.cat(unit)))
                if l>=28:
                    native=t.cat(ends)
                    X=extend(t,net,layer.float(),X,meta,cache,l,fp)
                    need(t.isfinite(X).all(),'finite')
                    cache.clear()
                if l in HEAD:
                    for label,values in [('native',bn),('tail32',fp)]:
                        scales[label+str(l)]=t.stack(values).reshape(-1,2,8,4).transpose(1,2).reshape(N,2,4).cpu().numpy()
                if l%3==0 or l>=22:log('B'+str(l),l+1,41)
        np.savez(D/'scales.npz',**scales)
        finish(D,t,net,native,X);log('done',41,41)
