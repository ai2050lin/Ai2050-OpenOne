"""Terminal head means. All prefixes remain natural. No weight changes or answer-selected routes."""
from p4476_cuda import util,np,HEAD,need,n,check_write
ARMS=['base','self','A','B','H','HZ','roll','adj','matched']
I={k:j for j,k in enumerate(ARMS)}
L=len(ARMS)
def cuda(d,q,nd,pd):
    t,old,log=n.runner(d,2700,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];length=len(rows)
    need(length%8==0 and L<=64,'sizes')
    def asdevice(a):return t.from_numpy(np.array(a)).view(t.bfloat16).cuda()
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        fresh=np.load(nd/'main_prefix.npy',mmap_mode='r')
        states=[asdevice(fresh[j:j+8]) for j in range(0,length,8)]
        del fresh
        meta=[old.inputs(net,rows[j:j+8])[1:3] for j in range(0,length,8)]
        means={k:asdevice(np.load(pd/'locked.npz')[k]) for k in ['A','B']}
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        for l in range(28,40):
            check_write(d,2**30)
            keep={}
            def store(key,val):keep.setdefault(key,[]).append(val.clone().contiguous())
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    pieces=[]
                    for beg in range(0,L,8):
                        cut=slice(beg,min(L,beg+8));size=cut.stop-beg
                        def kv(z,y):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut]
                            return buf.flatten(0,1)
                        a=kv(K,k1);v=kv(V,v1)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a,v,attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        i=HEAD[l][0];tag='A' if l==28 else 'B'
                        target=means[tag][8*j:8*j+8]
                        h=heads[:,:,i*128:(i+1)*128]
                        for label in (tag,'H','HZ'):h[I[label]]=target[:,:128]
                        h[I['self']]=h[0]
                        heads[I['adj'],:,(i+1)*128:(i+2)*128]=target[:,128:]
                        store('heads',h.transpose(0,1))
                    O=att.o_proj(pack(heads))
                    if l in HEAD:
                        v=O[:,:L].transpose(0,1)
                        # At B30 H and A have identical incoming streams. Thus H-A isolates the clamp.
                        ref=0 if l==28 else I['A']
                        effect=v[I['H']].float()-v[ref].float()
                        near=v[I['adj']].float()-v[0].float()
                        amp=effect.norm(dim=1,keepdim=True)
                        ctrl=near*amp/near.norm(dim=1,keepdim=True).clamp_min(1.e-12)
                        sizes=[amp[:,0],near.norm(dim=1)]
                        for key,delta in [('roll',effect.roll(1,-1)),('matched',ctrl)]:
                            orig=v[I[key]].float()
                            v[I[key]]=(orig+delta).to(v.dtype)
                            sizes.append((v[I[key]].float()-orig).norm(dim=1))
                        store('dose',t.stack(sizes,1))
                    mid=layer.post_attention_layernorm(pack(Y)+O)
                    if l==34:
                        G=mlp.gate_proj(mid);U=mlp.up_proj(mid)
                        z=mlp.act_fn(G)*U;col=9998
                        z[:,I['HZ'],col]=z[:,0,col]
                        for tag,x in [('gate',G),('up',U),('z',z)]:store(tag,x[:,:L,col])
                        M=mlp.down_proj(z)
                    else:M=mlp(mid)
                    ends[j]=unpack((pack(Y)+O)+M)
                out=t.cat(ends,1).transpose(0,1)[:length].contiguous()
                np.save(d/f'last{l+1}.npy',old.bits(out if l in [28,30,31,34,39] else out[:,:2]))
                if keep:np.savez(d/f'block{l}.npz',**{k:(t.cat(y).cpu().numpy() if k=='dose' else old.bits(t.cat(y))) for k,y in keep.items()})
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',util.logits(t,net,out));log('done',13,13)
