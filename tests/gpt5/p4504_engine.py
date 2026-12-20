"""Hold the nominal part signal fixed. Prefix, mask and RoPE belong to the recipient."""
from p4504_base import *
@threadpool_limits.wrap(limits=3)
def trace(D,q,spec):
    # Each specification gives the relative XORs for terminal residual and two pairs of heads, then the dose.
    rows=testrows(q);lengths(q);L=2*len(spec)
    need(L==32 and all(len({r['ids'][-1] for r in rows[i:i+8]})==1 for i in range(0,N,8)),'layout')
    t,old,log=live.runner(D)
    def vector(xs):return t.tensor(xs,device='cuda',dtype=t.long)
    def donor(idx):return t.arange(8,device='cuda')[None,:]^idx[:,None]
    arms=[a for a in spec for _ in range(2)]
    idE,idP=[donor(vector([a[k] for a in arms])) for k in [0,1]]
    A=vector([mix.idx(a[2]) for a in arms])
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
            live.disk(D);cache=[];unit=[];C=vector([int(l in [23,24,26,27])]*L)
            idC=donor(4*C)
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
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,6):
                        end=min(L,beg+6);size=end-beg;cut=slice(beg,end)
                        def kv(z,y,side):
                            buf=z[idC[cut]].contiguous()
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
                    if l>=28:cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),pin))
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
                X=nw.extend(t,net,layer.float(),X,meta,cache,l,L,C,None)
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

def match(D,refs):
    err={}
    def values(d,key):
        return f64(np.load(d/'unit.npy'))[:,:,None] if key=='unit' else np.load(d/'scores.npz')[key][:,:,:15]
    for key in ['native','unit','tail32']:
        z=values(D,key);need(z.shape[:2]==(N,32) and np.isfinite(z).all(),'outputs')
        err[key]=0.
        for d,arms in refs:
            x=values(d,key)
            for i,k in arms:
                e=float(np.max(np.abs(z[:,i]-x[:,k])))
                need(e<(1e-4 if key=='tail32' else 1e-12),'anchor '+str([key,i,k,e]))
                err[key]=max(err[key],e)
    return err
def records(D,q):
    top=np.load(D/'scores.npz')['native'][:,:,:11].argmax(-1);colors=q['design']['colors']
    return [dict(case=r['case_id'],noun=r['noun'],**{f'a{j}':colors[int(x)] for j,x in enumerate(top[i])})
              for i,r in enumerate(testrows(q))]

def blocks04(z):
    for key in ['native','tail32']:
        x=center(z[key])
        for label,y in [('ten',ten(x)),('eleven',x)]:
            v=y[:,::2]-y[:,1::2]
            yield key+'_'+label,v,y[:,::2],y[:,1::2]

def odd(x,n):
    # For a complete 2**n design, odd Walsh components add to half the difference of opposite corners.
    need(len(x)==2**n,'cube')
    u={k:sum((1-2*((i&k).bit_count()%2))*v for i,v in enumerate(x))/len(x)
       for k in range(len(x)) if k.bit_count()%2}
    need(np.allclose(sum(u.values()),(x[0]-x[-1])*.5,rtol=0,atol=1e-10),'closure')
    return u
def corners(q,x,names,title,rep,out):
    need(np.array_equal(x[-1],x[0][np.arange(N)^2]),'reverse')
    u=odd(x,len(names))
    v={name:u[1<<j] for j,name in enumerate(names)}
    v['joint']=sum(z for k,z in u.items() if k.bit_count()>1)
    m=masks04(q)['2'][:,0,:]
    for j,fr in enumerate(FRAMES):
        for tag in ['species','double']:
            t=segment(x[0],j,tag)
            ps={k:segment(a,j,tag) for k,a in v.items()}
            need(np.allclose(sum(ps.values()),t,rtol=0,atol=1e-10),'rebuild')
            key=title+'_'+fr+'_'+tag;r=rep[key]={}
            for k,p in ps.items():
                z=r[k]=fit01(q,t,p,t-p)
                z['passed']=passed03(z)
                # No CI on small fixed subgroups. Always count each register on its own.
                mask=m[:,None,:] if tag=='species' else m
                def sub(b):
                    den=np.sum(t*t*b[...,None]);return float(1-np.sum((t-p)**2*b[...,None])/den)
                z.update(equal=sub(mask),unequal=sub(~mask))
                out.append(dict(target=key,arm=k,R=z['R'][0],signed=z['signed'][0],gain=z['gain'][0],passed=z['passed']))
