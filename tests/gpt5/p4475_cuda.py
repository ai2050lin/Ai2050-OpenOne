"""P4475. Exact terminal edges, using the 8x64 kernel also for batched intervention worlds."""
import p4474_rescue as util
from p4475_natural import (np,HEAD,NEURON,h,need,n,k,natural,save,check_write,floats,b)
ARMS=['base','A','B','C','D','H','M','HM','AR','BR','CR','DR','HR','MR','Hadj','Madj',
      'HresetM','HZ','HMZ','onlyHZ','Z','Hgate','Hup','AV','BV','V','K','KV','preV','self','Hquarter','MZ']
L=len(ARMS)
SWAP={'A':['A','H','HM','HresetM','HZ','HMZ','Hgate','Hup'],
      'B':['B','H','HM','HresetM','HZ','HMZ','Hgate','Hup'],
      'C':['C','M','HM','HMZ','MZ'],'D':['D','M','HM','HMZ','MZ']}
def execute_cuda(d,q,oldids,newids,nd):
    t,old,log=n.runner(d,2700,12);t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];length=len(rows);full=rows+rows[:(-len(rows))%8]
    need(length==len(oldids)+len(newids) and length%2==0 and L<=64 and len(full)%8==0,'packing')
    def asdevice(a):return t.from_numpy(np.array(a)).view(t.bfloat16).cuda()
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    sel=t.arange(8,device='cuda')^1
    swap=lambda x:x.index_select(0,sel)
    I={name:i for i,name in enumerate(ARMS)}
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        fresh=np.load(nd/'main_prefix.npy',mmap_mode='r')[newids]
        if len(oldids):
            extra=rows[len(newids):];extra=extra+extra[:(-len(extra))%8]
            refs=np.load(h.D/'prefix12.npy',mmap_mode='r')[oldids]
            x=list(asdevice(np.concatenate([refs,refs[:(-len(refs))%8]])).split(8))
            meta=[old.inputs(net,extra[j:j+8])[1:3] for j in range(0,len(extra),8)]
            for l in range(12,28):
                with net.block(l) as layer:x=[old.apply(layer,v,mask,rot) for v,(mask,rot) in zip(x,meta,strict=True)]
                log('control prefix',l-11,16)
            past=old.bits(t.cat(x)[:len(oldids)])
            need(np.array_equal(past[:,-1],natural(rows[len(newids):],28)[:,3]),'control prefix')
            np.save(d/'control_prefix28.npy',past)
            fresh=np.concatenate([fresh,past])
            del x,meta
        states=list(asdevice(np.concatenate([fresh,fresh[:(-length)%8]])).split(8))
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
                if l in NEURON or l==34:
                    col=9998 if l==34 else NEURON[l][0]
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
                                for choice in (['V','KV',tag+'V','preV'] if value else ['K','KV']):
                                    line=I[choice]
                                    if not beg<=line<stop:continue
                                    v=z[:,i]
                                    buf[line-beg,:,i]=swap(v) if choice=='preV' else t.where(piv[:,:,None],swap(v),v)
                            buf[:,:,:,-1]=y[cut]
                            return buf.flatten(0,1)
                        a=kv(K,k1,False);v=kv(V,v1,True)
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a,v,attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        chunks.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(chunks)
                    def transfer(x,tag):
                        base=x[0].clone()
                        for name in SWAP[tag]:x[I[name]]=swap(base)
                        x[I['self']]=base
                        if tag in 'AB':
                            x[I['Hquarter']]+=((swap(base).float()-base.float())*.25).to(x.dtype)
                        else:x[I['HresetM']]=base
                    def controls(v,tag,family):
                        w=v[:,:L].transpose(0,1)
                        effect=w[I[tag]].float()-w[0].float()
                        u=effect.roll(1,-1)
                        was=w[I[family+'R']].float()
                        w[I[tag+'R']]=(w[0].float()+u).to(w.dtype)
                        w[I[family+'R']]=(was+u).to(w.dtype)
                        store(tag+'dose',t.stack([effect.norm(dim=1),(w[I[tag+'R']].float()-w[0].float()).norm(dim=1),
                                                  (w[I[family+'R']].float()-was).norm(dim=1)],1))
                    if l in HEAD:
                        view=heads[:,:,i*128:(i+1)*128];transfer(view,tag)
                        vv=heads[:,:,(i+1)*128:(i+2)*128];vv[I['Hadj']]=swap(vv[0])
                        store('heads',view.transpose(0,1))
                    O=att.o_proj(pack(heads))
                    if l in HEAD:controls(O,tag,'H')
                    mid=layer.post_attention_layernorm(pack(Y)+O)
                    if l in NEURON or l==34:
                        G=mlp.gate_proj(mid);U=mlp.up_proj(mid)
                        if l==34:
                            G[:,I['Hgate'],col]=G[:,0,col];U[:,I['Hup'],col]=U[:,0,col]
                        z=mlp.act_fn(G)*U;prod=z[:,:L,col].T
                        if l in NEURON:
                            tag='C' if l==30 else 'D';transfer(prod,tag)
                            z[:,I['Madj'],col+1]=swap(z[:,0,col+1])
                        else:
                            for key in ['HZ','HMZ','MZ','self']:prod[I[key]]=prod[0]
                            prod[I['onlyHZ']]=prod[I['H']]
                            prod[I['Z']]=swap(prod[0])
                        for key,vals in [('gate',G),('up',U),('z',z)]:store(key,vals[:,:L,col])
                        M=mlp.down_proj(z)
                        if l in NEURON:controls(M,tag,'M')
                    else:M=mlp(mid)
                    ends[j]=unpack((pack(Y)+O)+M)
                out=t.cat(ends,1).transpose(0,1)[:length].contiguous()
                np.save(d/f'last{l+1}.npy',old.bits(out))
                if keep:
                    np.savez(d/f'block{l}.npz',**{name:(t.cat(vals)[:length].cpu().numpy() if name.endswith('dose')
                        else old.bits(t.cat(vals)[:length])) for name,vals in keep.items()})
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',util.logits(t,net,out));log('done',13,13)
