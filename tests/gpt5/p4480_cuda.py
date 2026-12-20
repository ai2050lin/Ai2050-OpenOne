"""Held subspan blocks, exact natural replay, 9998 interventions confined to one up row or product."""
from p4480_tangent import (TAGS,METHODS,np,base,gpu,HEAD,paths,sent,masks,need,check_write)
MODES=['block','top32','dynamic','weight','natural','random','predicted','direct','U','Z','roll']
ARMS=['base','self']+[tag+'_'+mode for tag in TAGS for mode in MODES]
I={k:j for j,k in enumerate(ARMS)}
L=len(I)
def loc(tag,m='block'):return I[tag+'_'+m]
def cuda(d,q,locked):
    t,old,log=base.n.runner(d,2700,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];N=len(rows);need(N==680 and L==len(ARMS)<=64,'size')
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    def bf(x):return t.from_numpy(x.copy()).view(t.bfloat16).cuda()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        prefix=np.load(paths.D/'prefix.npy',mmap_mode='r')
        states=[bf(prefix[i:i+8]) for i in range(0,N,8)]
        del prefix
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,N,8)]
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        mask0=t.from_numpy(masks(rows)).cuda()
        ranks=t.from_numpy(locked['rank'].astype('int64')).cuda()
        forecast=t.from_numpy(np.stack([locked[k][:,:,1] for k in ['estimate','direct']])).float().cuda()
        for l in range(28,40):
            check_write(d,2**30);keep={}
            def store(key,val):keep.setdefault(key,[]).append(val.clone().contiguous())
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(8*j,8*j+8);raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    _,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,8):
                        end=min(L,beg+8);size=end-beg;cut=slice(beg,end)
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut]
                            return buf
                        a=kv(K,k1);v=kv(V,v1)
                        if l in HEAD:
                            for r,tag in enumerate(TAGS):
                                lo=max(beg,loc(tag));hi=min(end,loc(tag)+len(MODES))
                                if hi>lo:v[lo-beg:hi-beg,:,HEAD[l]].masked_fill_(mask0[r,ix][None,:,:,None],0.)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a.flatten(0,1),v.flatten(0,1),
                             attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        h=HEAD[l];sub=slice(128*h,128*(h+1))
                        heads[1,:,sub]=heads[0,:,sub]
                        store('heads',heads[[0,loc('end'),loc('early')],:,sub].transpose(0,1))
                    pre=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(pre)
                    if l==34:
                        col=9998;G=mlp.gate_proj(mid);U=mlp.up_proj(mid)
                        store('x',mid[:,[0,loc('end'),loc('early')]])
                        store('gate',G[:,:L,col]);store('raw',U[:,:L,col])
                        U[:,1,col]=U[:,0,col]
                        for r,tag in enumerate(TAGS):
                            i=loc(tag)
                            need(t.equal(mid[:,i:i+len(MODES)],mid[:,i:i+1].expand(-1,len(MODES),-1)),'upstream')
                            delta=(mid[:,0].float()-mid[:,i].float())*mlp.up_proj.weight[col].float()
                            def add(mode,diff):
                                U[:,loc(tag,mode),col]=(U[:,i,col].float()+diff).to(U.dtype)
                            for m,k in enumerate(METHODS):
                                terms=delta.gather(1,ranks[r,ix,m])
                                if not m:add('top32',terms[:,:32].sum(1))
                                add(k,terms.sum(1))
                            add('predicted',-forecast[0,r,ix]);add('direct',-forecast[1,r,ix])
                            U[:,loc(tag,'U'),col]=U[:,0,col]
                        store('up',U[:,:L,col])
                        z=mlp.act_fn(G)*U;prod=z[:,:L,col]
                        for tag in TAGS:prod[:,loc(tag,'Z')]=prod[:,0]
                        store('z',prod)
                        M=mlp.down_proj(z)
                        for tag in TAGS:
                            y=M[:,loc(tag,'roll')];start=y.float()
                            delta=M[:,loc(tag,'Z')].float()-M[:,loc(tag)].float()
                            y.copy_((start+delta.roll(1,-1)).to(y.dtype))
                            store(tag+'dose',t.stack([delta.norm(dim=1),(y.float()-start).norm(dim=1)],1))
                    else:M=mlp(mid)
                    ends[j]=unpack(pre+M)
                out=t.cat(ends,1).transpose(0,1).contiguous()
                target=np.load(sent.D/f'main_hs{l+1:02d}.npy',mmap_mode='r')[:,-1]
                need(all(np.array_equal(old.bits(out[:,r]),target) for r in [0,1]),'terminal '+str(l))
                if keep:np.savez(d/f'block{l}.npz',**{k:(t.cat(y).cpu().numpy() if k.endswith('dose') else old.bits(t.cat(y))) for k,y in keep.items()})
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',base.util.logits(t,net,out));log('done',13,13)
