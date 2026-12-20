"""Separate suffix V by positions, layer bands and physical GQA groups.
Rows are indexed by the supplier of N. Peer E except 0,27,28. Peer K except 0,3.
All measurements of V to O columns use the same N-arm query within a layer.
"""
from p4506_base import *
import p4506_terminal as tr
NAMES=['natural','N','NV','C']+['g'+str(i) for i in range(8)]+['omit'+str(i) for i in range(8)]+[
    'part','rest','early','middle','late','G36','G25','NownE','NVownE','noEarly','noMiddle','noLate']
def masks(l):
    # Each row gives the 8 V sources at the part and elsewhere in the suffix.
    zero=np.zeros(8,bool);one=~zero;G=np.eye(8,dtype=bool)
    group=np.arange(8);a=np.isin(group,[3,6]);b0=np.isin(group,[2,5])
    t=[one&(l<28),one&(28<=l<34),one&(l>=34)]
    r=[one,zero,one,one,*G,*~G,one,zero,*t,a,b0,zero,one,*~np.array(t)]
    out=np.stack([r,r],1);out[20,1]=False;out[21,1]=True
    need(out.shape==(32,2,8) and np.all(out[4:12]^out[12:20]) and np.all(out[20]^out[21])
         and np.all(out[22:25].sum(0)==1) and np.all(out[22:25]^out[29:32]),'partition')
    return out
def layout(q):
    rows=testrows(q);lengths(q);pos=strata(q)[DEV:]
    cut=np.array([max(r['spans']['N'])+1+64-len(r['ids']) for r in rows])
    for j,r in enumerate(rows):
        a=rows[j^2]
        need(cut[j]<=pos[j]<63 and r['ids'][max(r['spans']['N'])+1:]==a['ids'][max(a['spans']['N'])+1:],'suffix tokens')
        need(cut[j]==cut[j-j%8] and pos[j]==pos[j-j%8],'part')
    return cut,pos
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
        base=read(key,peer);full=read(key,v)
        out=t.where(group[1][None,:,:,None],full,base)
        part=peer.clone();part[:,:,p]=v[:,:,p]
        rest=v.clone();rest[:,:,p]=peer[:,:,p]
        out[:,:,20]=read(key,part)[:,:,20]
        out[:,:,21]=read(key,rest)[:,:,21]
        natural=read(k,v)
        out[:,:,[0,3]]=natural[:,:,[0,3]]
        keep.append(out.transpose(1,2).reshape(8,32,-1))
    y=X+att.o_proj(t.cat(keep))
    return t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in y.split(80)])
def column_energy(t,att,q,kself,k,v,pa,mask,cut):
    # Hold N's current query, suffix keys, normalization and final KV fixed.
    # Separate columns may cancel. Their squared norms are NOT a decomposition
    # of squared total output and are not causal tests of individual weights.
    z=q.float()[:, :,None]@k.float().transpose(-2,-1)
    z[:,:,:,-1]=(q.float()*kself.float()).sum(-1,keepdim=True)
    w=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
    dv=v[:,:,cut:-1].float()-v[pa,:,cut:-1].float()
    return (w[:,:,:,cut:-1]@dv).reshape(8,5120)
@threadpool_limits.wrap(limits=3)
def trace(D,q):
    rows=testrows(q);cuts,positions=layout(q)
    source=np.stack([masks(l) for l in range(23,40)])
    naturalE=[0,27,28]
    np.savez(D/'sources.npz',scheme=source,cut=cuts,part=positions,naturalE=naturalE,naturalK=[0,3])
    t,old,log=runner06(D);energy=[];before=[];onorm=[];last=[]
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,rows)
        need(net.G==5,'GQA');pa=t.arange(8,device='cuda')^2
        ends=[]
        for l in range(40):
            live.disk(D);cache=[];unit=[];local=[]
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
                    group=scheme.repeat_interleave(net.G,2)
                    loc=t.arange(cut,63,device='cuda')
                    choose=t.where((loc==p)[None,None,:],group[:,0,:,None],group[:,1,:,None])
                    key=K.clone();key[:,:,cut:-1]=alt[:,:,cut:-1]
                    def change(sl,a,v):
                        a[:,:,:,cut:-1]=key[None,:,:,cut:-1]
                        if sl.start==0:a[[0,3],:,:,cut:-1]=K[None,:,:,cut:-1]
                        v[:,:,:,cut:-1]=t.where(choose[sl,None,:,:,None],V[None,:,:,cut:-1],vp[None,:,:,cut:-1])
                    H=tr.attend(t,att,mask,q1,k1,v1,K,V,change)
                    local.append(column_energy(t,att,q1[1],k1[1],key,V,pa,mask,cut))
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),
                        alt[:,::net.G,cut:-1].contiguous(),cut,p))
                    ends[j]=tr.step(t,layer,Y,H,l,unit)
                    if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural replay')
                if l==34:np.save(D/'unit.npy',old.bits(t.cat(unit)))
                vec=t.cat(local);W=att.o_proj.weight.float()
                s=vec.square().reshape(2,680,-1).sum(1);w=W.square().sum(0)
                energy.append((s*w).cpu().numpy());before.append(s.cpu().numpy());onorm.append(w.cpu().numpy())
                last.append((vec@W.T).square().sum(1).cpu().numpy());del W,vec
                if l>=28:
                    native=t.cat(ends);X=extend(t,net,layer.float(),X,meta,cache,l,scheme)
                    need(t.isfinite(X).all(),'finite');cache.clear()
                log('B'+str(l),l+1,41)
        np.savez(D/'columns.npz',energy=energy,raw=before,O2=onorm,total=last)
        tr.finish(D,t,net,native,X);log('done',41,41)
