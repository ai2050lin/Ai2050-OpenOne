"""P4476. One independent dyad (2 names x 2 orders x 2 subjects) per CUDA pack."""
import p4474_rescue as util
from p4475_natural import np,HEAD,need,n,check_write
ARMS=['base','self','H','A','B','HR','Hadj','K','V','KV','HZ','onlyHZ','Hgate','Hup',
      'Z','Zg','Zu','ZR','aliasH','oppositeH','aliasHZ','aliasZ','oppositeZ','Zadj']
L=len(ARMS)
def cuda(d,q,nd):
    t,old,log=n.runner(d,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];length=len(rows);full=rows
    need(length%8==0 and L<=64 and all(r['pair']==rows[i^6]['pair'] and r['name']!=rows[i^6]['name']
        and r['order']!=rows[i^6]['order'] and r['side']==rows[i^6]['side'] for i,r in enumerate(rows)),'aliases')
    def asdevice(a):return t.from_numpy(np.array(a)).view(t.bfloat16).cuda()
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    sel=t.arange(8,device='cuda')^1
    swap=lambda x:x.index_select(0,sel)
    I={name:i for i,name in enumerate(ARMS)}
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        fresh=np.load(nd/'main_prefix.npy',mmap_mode='r')
        alternate=t.arange(8,device='cuda')^6
        states=[asdevice(fresh[j:j+8]) for j in range(0,length,8)]
        del fresh
        meta=[old.inputs(net,full[j:j+8])[1:3] for j in range(0,len(full),8)]
        diff=np.zeros((len(full),64),bool)
        for j,x in enumerate(full):
            v=full[j^1]
            need(len(x['ids'])==len(v['ids']) and x['changed']==v['changed'],'slots')
            diff[j,np.array(x['changed'])-len(x['ids'])]=True
        np.save(d/'diff.npy',diff[:length])
        dx=t.from_numpy(diff).cuda()
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        for l in range(28,40):
            check_write(d,2**30)
            keep={}
            def store(key,val):keep.setdefault(key,[]).append(val.clone().contiguous())
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                if l in HEAD:
                    i=HEAD[l][0]
                    np.savez(d/f'weights{l}.npz',O=old.bits(att.o_proj.weight[:,128*i:128*(i+1)]),
                         V=old.bits(att.v_proj.weight[(i//5)*128:(i//5+1)*128]))
                if l==34:
                    col=9998
                    np.savez(d/f'mlp{l}.npz',down=old.bits(mlp.down_proj.weight[:,col]),
                             gate=old.bits(mlp.gate_proj.weight[col]),up=old.bits(mlp.up_proj.weight[col]))
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    piv=dx[j*8:j*8+8]
                    if l in HEAD:
                        i=HEAD[l][0];tag='A' if l==28 else 'B'
                        store('q',Q[:,i,-1]);store('k',K[:,i]);store('v',V[:,i])
                    chunks=[]
                    for beg in range(0,L,8):
                        stop=min(L,beg+8);cut=slice(beg,stop);size=stop-beg
                        def kv(z,y,value):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            if l in HEAD:
                                for choice in (['V','KV'] if value else ['K','KV']):
                                    line=I[choice]
                                    if not beg<=line<stop:continue
                                    v=z[:,i]
                                    buf[line-beg,:,i]=t.where(piv[:,:,None],swap(v),v)
                            buf[:,:,:,-1]=y[cut]
                            return buf.flatten(0,1)
                        a=kv(K,k1,False);v=kv(V,v1,True)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a,v,attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        chunks.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(chunks)
                    def controls(v,tag,family):
                        w=v[:,:L].transpose(0,1)
                        effect=w[I[tag]].float()-w[0].float()
                        amp=effect.norm(dim=1,keepdim=True)
                        u=effect.index_select(0,alternate)
                        alt=u*(amp/u.norm(dim=1,keepdim=True).clamp_min(1.e-12))
                        sizes=[amp[:,0]]
                        for name,direction in [(family+'R',effect.roll(1,-1)),('alias'+family,alt),('opposite'+family,-alt)]:
                            was=w[I[name]].float()
                            w[I[name]]=(was+direction).to(w.dtype)
                            sizes.append((w[I[name]].float()-was).norm(dim=1))
                        if family=='H':w[I['aliasHZ']]=w[I['aliasH']]
                        store(tag+'dose',t.stack(sizes,1))
                    if l in HEAD:
                        view=heads[:,:,i*128:(i+1)*128]
                        for label in [tag,'H','HZ','Hgate','Hup']:view[I[label]]=swap(view[0])
                        view[I['self']]=view[0]
                        vv=heads[:,:,(i+1)*128:(i+2)*128];vv[I['Hadj']]=swap(vv[0])
                        store('heads',view.transpose(0,1))
                    O=att.o_proj(pack(heads))
                    if l in HEAD:controls(O,tag,'H')
                    mid=layer.post_attention_layernorm(pack(Y)+O)
                    if l==34:
                        G=mlp.gate_proj(mid);U=mlp.up_proj(mid)
                        G[:,I['Hgate'],col]=G[:,0,col];U[:,I['Hup'],col]=U[:,0,col]
                        G[:,I['Zg'],col]=swap(G[:,0,col]);U[:,I['Zu'],col]=swap(U[:,0,col])
                        z=mlp.act_fn(G)*U;prod=z[:,:L,col].T
                        for key in ['HZ','aliasHZ','self']:prod[I[key]]=prod[0]
                        prod[I['onlyHZ']]=prod[I['H']]
                        prod[I['Z']]=swap(prod[0])
                        z[:,I['Zadj'],col+1]=swap(z[:,0,col+1])
                        for key,vals in [('gate',G),('up',U),('z',z)]:store(key,vals[:,:L,col])
                        M=mlp.down_proj(z)
                        controls(M,'Z','Z')
                    else:M=mlp(mid)
                    ends[j]=unpack((pack(Y)+O)+M)
                out=t.cat(ends,1).transpose(0,1)[:length].contiguous()
                np.save(d/f'last{l+1}.npy',old.bits(out if l in [28,30,33,34,39] else out[:,:2]))
                if keep:
                    np.savez(d/f'block{l}.npz',**{name:(t.cat(vals)[:length].cpu().numpy() if name.endswith('dose')
                        else old.bits(t.cat(vals)[:length])) for name,vals in keep.items()})
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',util.logits(t,net,out));log('done',13,13)
