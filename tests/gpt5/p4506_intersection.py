"""Interaction of suffix position and layer in natural questions; identity swaps under common E, N, K."""
from p4506_base import *
import p4506_terminal as tr,p4506_value as val
NAMES=['natural','N','NV','C']+['cube'+str(i) for i in range(16)]+['P'+str(i) for i in range(23,28)]+[
    'earlyAlias','earlyWrong','partAlias','partWrong','suffixAlias','suffixWrong','earlyG36']
def masks(l):
    # XOR relative to the plant whose name segment is held fixed. No bit 4.
    m=np.full((32,2,8),2,dtype=np.int64)
    m[[0,2,3]]=0
    for i in range(16):
        for pos in [0,1]:
            if i&(1<<(pos+2*int(l>=28))):m[4+i,pos]=0
    if l<28:
        m[20+l-23,0]=0
        m[25,0]=1;m[26,0]=3
        m[31,0,[3,6]]=0
    m[27,0]=1;m[28,0]=3;m[29]=1;m[30]=3
    need(m.min()>=0 and m.max()<=3 and np.all(m[4:20]+m[19:3:-1]==2),'factors')
    return m
def route(t,sl,v,V,scheme,cut,p,axes):
    # Independent selection along sample, group and position axes.
    g=scheme[sl].repeat_interleave(5,2)
    loc=t.arange(cut,63,device=V.device)
    which=t.where((loc==p)[None,None,:],g[:,0,:,None],g[:,1,:,None])
    idx=which[:,None]^axes[None,:,None,None]
    hd=t.arange(40,device=V.device)
    v[:,:,:,cut:-1]=V[idx,hd[None,None,:,None],loc[None,None,None,:]]
def extend(t,net,layer,X,meta,cache,l,scheme):
    att=layer.self_attn;keep=[]
    group=scheme.repeat_interleave(net.G,2).permute(1,2,0)
    for i,((mask,rot),(k,v,alt,cut,p)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        peer=v.clone();peer[:,:,cut:-1]=v[t.arange(8,device=v.device)^2,:,cut:-1]
        key=k.clone();key[:,:,cut:-1]=alt.repeat_interleave(net.G,1).float()
        def read(kw,vw):
            z=q0@kw.transpose(-2,-1)
            z[:,:,:,-1]=(q0*k0).sum(-1)
            z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
            return z[:,:,:,:-1]@vw[:,:,:-1]+z[:,:,:,-1:]*v0
        axis=t.arange(8,device=v.device)
        out=read(key,peer)
        for src,rest in [(0,0),(0,2),(2,0),(1,1),(1,2),(3,3),(3,2)]:
            u=v.clone()
            u[:,:,cut:-1]=v[axis^rest,:,cut:-1]
            u[:,:,p]=v[axis^src,:,p]
            rows=(group[0]==src)&(group[1]==rest)
            out=t.where(rows[None,:,:,None],read(key,u),out)
        natural=read(k,v)
        out[:,:,[0,3]]=natural[:,:,[0,3]]
        keep.append(out.transpose(1,2).reshape(8,32,-1))
    y=X+att.o_proj(t.cat(keep))
    return t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in y.split(80)])
@threadpool_limits.wrap(limits=3)
def trace(D,q):
    rows=testrows(q);cuts,positions=val.layout(q)
    source=np.stack([masks(l) for l in range(23,40)])
    naturalE=[0]
    np.savez(D/'sources.npz',scheme=source,cut=cuts,part=positions,naturalE=naturalE,naturalK=[0,3])
    t,old,log=runner06(D)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,rows)
        need(net.G==5,'GQA');pa=t.arange(8,device='cuda')^2
        axes=t.arange(8,device='cuda')
        ends=[]
        for l in range(40):
            live.disk(D);cache=[];unit=[]
            if l==28:X=t.cat(ends).float().contiguous()
            with net.block(l) as layer:
                att=layer.self_attn
                if l<23:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==22:
                            a=states[j][:,-1];y=a[pa,None,:].repeat(1,32,1);y[:,naturalE]=a[:,None];ends.append(y)
                    if l%4==0 or l==22:log('B'+str(l),l+1,41)
                    continue
                scheme=t.tensor(source[l-23],device='cuda')
                for j,(mask,rot) in enumerate(meta):
                    cut=int(cuts[j*8]);p=int(positions[j*8]);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j];Q,K,V=net.qkv(layer,raw,rot)
                    _,alt,vp=net.qkv(layer,raw[pa],rot)
                    equal=(mask[:,:,-1].sum(-1)==mask[pa,:,-1].sum(-1))[:,0]
                    need(t.equal(vp,V[pa]) and t.equal(K[pa][equal],alt[equal]),'keys and values')
                    q1,k1,v1=tr.terminal(t,net,layer,Y,rot)
                    def change(sl,a,v):
                        a[:,:,:,cut:-1]=alt[None,:,:,cut:-1]
                        if sl.start==0:a[[0,3],:,:,cut:-1]=K[None,:,:,cut:-1]
                        route(t,sl,v,V,scheme,cut,p,axes)
                    H=tr.attend(t,att,mask,q1,k1,v1,K,V,change)
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),
                        alt[:,::net.G,cut:-1].contiguous(),cut,p))
                    ends[j]=tr.step(t,layer,Y,H,l,unit)
                    if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural replay')
                if l==34:np.save(D/'unit.npy',old.bits(t.cat(unit)))
                if l>=28:
                    native=t.cat(ends);X=extend(t,net,layer.float(),X,meta,cache,l,scheme)
                    need(t.isfinite(X).all(),'finite');cache.clear()
                log('B'+str(l),l+1,41)
        tr.finish(D,t,net,native,X);log('done',41,41)
