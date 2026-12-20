"""P4502: match natural BF16 plus FP32 answer replay under independent receiver changes."""
from p4502_base import *

def extend(t,net,layer,X,meta,cache,l,L,C,hook):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v,pin)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        def read(k,v):
            z=q0@k.transpose(-2,-1)
            z[:,:,:,-1]=(q0*k0).sum(-1)
            z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
            return z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        out=read(k,v)
        if C.any():out=t.where(C[None,None,:,None].bool(),read(k.roll(4,0),v.roll(4,0)),out)
        out=out.transpose(1,2).reshape(8,L,-1)
        if pin is not None:
            h=128*HEAD[l];out[:,:,h:h+256]=pin.float()
        keep.append(out)
    y=X+att.o_proj(t.cat(keep))
    vals=[]
    for u in y.split(80):
        mid=layer.post_attention_layernorm(u);ml=layer.mlp
        if l==34 and hook:
            z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
            M=ml.down_proj(z)
            hook(t,ml,u,M,z,L,'tail32')
            del z
        else:M=ml(mid)
        vals.append(u+M)
    return t.cat(vals)

@threadpool_limits.wrap(limits=3)
def replay(D,q,arms,anchors,hook=None):
    # arms = (saved pin arm, E, C, P). C also accepts a sequence of block numbers.
    rows=testrows(q);L=len(arms)
    need(arms[0]==('base',0,0,0) and L<=64 and origins(q)==dict(samePosition=N,sameLast=N),'grid')
    t,old,log=live.runner(D)
    def vector(xs):return t.tensor(xs,device='cuda',dtype=t.long)
    def donor(idx):return t.arange(8,device='cuda')[None,:]^(idx[:,None]*4)
    A=vector([mix.idx(a[0]) for a in arms])
    idE=donor(vector([a[1] for a in arms]));idP=donor(vector([a[3] for a in arms]))
    def which(l):return vector([int(l in c) if isinstance(c,(tuple,list)) else c for _,_,c,_ in arms])
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[];trace={}

        for i in range(0,len(rows),8):
            x,mask,rot,pos=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
            need(all(t.equal(v[:4],v[4:]) for v in (mask,*rot)),'position or mask')
        for l in range(40):
            live.disk(D);cache=[];unit=[];C=which(l)
            idC=donor(C)
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<28:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==27:ends.append(states[j][:,-1][idE].contiguous())
                    if l==27:X=t.cat(ends,1).transpose(0,1).float().contiguous()
                    if l%4==3:log('B'+str(l),l+1,41)
                    continue
                if l in HEAD:
                    saved=t.tensor(np.load(mix.D/f'pin{l}.npy'),device='cuda').view(t.bfloat16)
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[idC[cut]].contiguous()
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h=HEAD[l]*128
                        pair=heads[0,:,h:h+256].clone()
                        need(t.equal(pair[:,:128],saved[ix,0]),'same head')
                        pin=pair[idP]
                        pin[:,:,:128]=saved[ix][idP,A[:,None]]
                        heads[:,:,h:h+256]=pin
                        pin=pin.transpose(0,1).contiguous()
                    else:pin=None
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        unit.append(z[:,:L,9998].contiguous());M=ml.down_proj(z)
                        if hook:hook(t,ml,pre0,M,z,L,'native')
                        del z
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)
                    if l<39:need(t.equal(ends[j][0],states[j][:,-1]),'natural replay')
                if l==34:
                    unit0=old.bits(t.cat(unit));np.save(D/'unit.npy',unit0)
                    for a,b in anchors:
                        need(np.array_equal(unit0[:,a],np.load(mix.D/'unit.npy')[:,mix.idx(b)]),'unit')
                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l,L,C,hook)
                need(t.isfinite(X).all(),'finite')
                cache.clear();log('B'+str(l),l+1,41)
        raw=live.base.util.logits(t,net,native.contiguous())
        ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
        weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
        def readout(v):
            z=norm(v.float())@weights.T
            return t.stack([r.logsumexp(-1) for r in z.split(sizes,-1)],-1).cpu().numpy()
        np.savez(D/'scores.npz',native=raw,tail32=readout(X))
        log('done',41,41)


def compare(D,anchors):
    z=np.load(D/'scores.npz');a=np.load(mix.D/'scores.npz')
    err={}
    for i,k in anchors:
        j=mix.idx(k)
        need(np.array_equal(z['native'][:,i,:15],a['native'][:,j,:15]),'native '+k)
        err[k]=float(np.max(abs(z['tail32'][:,i]-a['tail32'][:,j])))
        need(err[k]<1e-4,'tail32 '+k)
    return z,err
