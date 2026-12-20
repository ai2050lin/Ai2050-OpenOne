"""Apply independently specified XOR sources for suffix keys and values, retaining name-bank positions."""
from p4505_base import *
ALL=list(range(23,40))
EARLY=list(range(23,28))
LATE=list(range(28,40))
def arm(e,p,d,k,v,donor=2,legacy=False):
    # Sources are full relative XORs, including the part bit. 0 and 4 mean same name.
    def route(L):
        return [(int(l in FOUR and not (legacy and l in L))*4)^(donor if l in L else 0) for l in ALL]
    return [e,p,d,route(k),route(v)]

def extend(t,net,layer,X,meta,cache,l,L,selectors):
    att=layer.self_attn;keep=[]
    for i,((mask,rot),(k,v,pin,alts,cut)) in enumerate(zip(meta,cache)):
        y=X[8*i:8*i+8]
        q0,k0,v0=net.qkv(layer,y,tuple(s[:,-1:].float() for s in rot))
        k=k.repeat_interleave(net.G,1).float();v=v.repeat_interleave(net.G,1).float()
        def read(k,v):
            z=q0@k.transpose(-2,-1)
            z[:,:,:,-1]=(q0*k0).sum(-1)
            z=(z*att.scaling).masked_fill(~mask[:,:,-1:],-t.inf).softmax(-1)
            return z[:,:,:,:-1]@v[:,:,:-1]+z[:,:,:,-1:]*v0
        out=read(k,v)
        for (ks,vs),switch in selectors.items():
            def bank(x,h,side):
                if h==0:return x
                tmp=x.clone();tmp[:,:,cut:-1]=alts[h][side].repeat_interleave(net.G,1).float()
                return tmp
            updated=read(bank(k,ks,0),bank(v,vs,1))
            out=t.where(switch[None,None,:,None].bool(),updated,out)
        out=out.transpose(1,2).reshape(8,L,-1)
        if pin is not None:
            h=128*HEAD[l];out[:,:,h:h+256]=pin.float()
        keep.append(out)
    y=X+att.o_proj(t.cat(keep))
    vals=[]
    for u in y.split(80):
        mid=layer.post_attention_layernorm(u);ml=layer.mlp
        M=ml(mid)
        vals.append(u+M)
    return t.cat(vals)

@threadpool_limits.wrap(limits=3)
def trace(D,q,spec):
    # Relative XOR for E, P, dose name, relative XOR for the suffix. The prefix through noun is the anchor.
    rows=testrows(q);lengths(q);L=2*len(spec)
    need(L==32 and all(len({r['ids'][-1] for r in rows[i:i+8]})==1 for i in range(0,N,8)),'layout')
    t,old,log=live.runner(D)
    def vector(xs):return t.tensor(xs,device='cuda',dtype=t.long)
    def donor(idx):return t.arange(8,device='cuda')[None,:]^idx[:,None]
    arms=[a for a in spec for _ in range(2)]
    idE,idP=[donor(vector([a[k] for a in arms])) for k in [0,1]]
    A=vector([mix.idx(a[2]) for a in arms])
    axis=t.arange(8,device='cuda')
    source=np.array([[a[3],a[4]] for a in arms],dtype='int64')
    need(source.shape==(32,2,17) and source.min()>=0 and source.max()<=7,'donor grid')
    np.save(D/'sources.npy',source)
    bounds=[max(r['spans']['N'])+1+64-len(r['ids']) for r in rows]
    for i,r in enumerate(rows):
        left=min(r['spans']['N']);right=max(r['spans']['N'])+1
        for h in {int(z)&3 for z in np.unique(source)}:
            a=rows[i^h]
            need(bounds[i]==bounds[i^h] and right<=min(r['spans']['P']) and
                r['ids'][:left]==a['ids'][:min(a['spans']['N'])] and r['ids'][right:]==a['ids'][max(a['spans']['N'])+1:],'only name')
    change=t.tensor(fixed(q),device='cuda')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];meta=[];ends=[]

        for i in range(0,len(rows),8):
            x,mask,rot,_=old.inputs(net,rows[i:i+8]);states.append(x);meta.append((mask,rot))
            need(all(t.equal(v[:4],v[4:]) for v in (mask,*rot)),'position or mask')

        for l in range(40):
            if l==28:
                X=t.cat(ends,1).transpose(0,1).float().contiguous()
            live.disk(D);cache=[];unit=[];base=4 if l in FOUR else 0
            if l>=23:
                group=source[:,:,l-23]
                keys=sorted(set(group.ravel())-{base})
                need(l<28 or (group<4).all(),'late part')
                ix0=vector(group.tolist())
                selectors={a:vector([int(tuple(b)==a) for b in group]) for a in sorted(set(map(tuple,group))) if a!=(base,base)}
                need(sum(selectors.values()).max()<=1 if selectors else True,'disjoint')
                donors=[donor(ix0[:,side]) for side in (0,1)]
            with net.block(l) as layer:
                att=layer.self_attn;ml=layer.mlp
                if l<23:
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                        if l==22:ends.append(states[j][:,-1][idE].contiguous())
                    if l%4==3 or l==22:log('B'+str(l),l+1,41)
                    continue
                if l in HEAD:
                    saved=t.tensor(np.load(mix.D/f'pin{l}.npy'),device='cuda').view(t.bfloat16)
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(j*8,8*j+8);raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Y=ends[j]
                    Q,K,V=net.qkv(layer,raw,rot)
                    need(len(set(bounds[ix]))==1,'fixed boundary')
                    sx=bounds[j*8]
                    alt={}
                    for h0 in keys:
                        perm=axis^int(h0)
                        _,ka,va=net.qkv(layer,raw[perm],rot)
                        same=(mask[:,:,-1].sum(-1)==mask[perm,:,-1].sum(-1))[:,0]
                        need(t.equal(va,V[perm]) and t.equal(ka[same],K[perm][same]),'K/V donor')
                        alt[h0]=(ka[:,:,sx:-1],va[:,:,sx:-1])
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y,side):
                            buf=z[axis^base][None].repeat(size,1,1,1,1)
                            buff=buf[:,:,:,sx:-1]
                            for h0,kv0 in alt.items():
                                buff.copy_(t.where((ix0[cut,side]==int(h0))[:,None,None,None,None],kv0[side][None],buff))
                            if side:
                                need(t.equal(buff,z[donors[side][cut],: ,sx:-1]),'actual V donor')
                            buf[:,:,:,-1]=y[cut];return buf
                        a=kv(K,k1,0);v=kv(V,v1,1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l==25:
                        heads[1::2]=heads[1::2].float()+change[None,ix]
                    if l in HEAD:
                        h=HEAD[l]*128
                        natural=t.nn.functional.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=att.scaling)
                        pair=natural[:,:,-1].reshape(8,5120)[:,h:h+256].contiguous()
                        del natural
                        need(t.equal(pair[:,:128],saved[ix,0]),'same head')
                        pin=pair[idP]
                        pin[:,:,:128]=saved[ix][idP,A[:,None]]
                        heads[:,:,h:h+256]=pin
                        pin=pin.transpose(0,1).contiguous()
                    else:pin=None
                    if l>=28:
                        subset={h0:tuple(a[:,::net.G].contiguous() for a in pair0) for h0,pair0 in alt.items()}
                        cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin,subset,sx))
                    pre0=pack(Y)+att.o_proj(pack(heads));mid=layer.post_attention_layernorm(pre0)
                    if l==34:
                        z=ml.act_fn(ml.gate_proj(mid))*ml.up_proj(mid)
                        unit.append(z[:,:L,9998].contiguous());M=ml.down_proj(z)
                        del z
                    else:M=ml(mid)
                    ends[j]=unpack(pre0+M)


                if l<28:
                    log('B'+str(l),l+1,41)
                    continue
                if l==34:
                    unit0=old.bits(t.cat(unit));np.save(D/'unit.npy',unit0)

                native=t.cat(ends,1).transpose(0,1)
                # net.block discards each layer after this iteration. No disk weight change.
                X=extend(t,net,layer.float(),X,meta,cache,l,L,selectors)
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
