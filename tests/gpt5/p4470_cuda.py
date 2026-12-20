"""Qwen3-14B final-edge intervention engine. Native sequence shape retained in SDPA."""
from p4470_heads import np,need,read,save,D,ARM,flag,parent,a,g
from p4469_cuda import memory
def heads(q,s):
    masks=flag(ARM)
    return run(q,D,masks,masks,{0:'base',1:'all',list(ARM).index('early_only1'):'early_g1'},capture=True)
def run(q,d,key,value,anchors,capture=False,extra=None,inputs=None):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    old.shared=memory
    log=loggers(d,2400);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    rt=read(d/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(d/'runtime.json',rt)
    rows=q['cases'];L=key.shape[1]
    device='cuda'
    need(L<=64 and len(rows)%8==0,'packing')
    def bf(x):return t.from_numpy(np.array(x)).view(t.bfloat16).cuda()
    def pack(y):return t.nn.functional.pad(y.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(y):return y[:,:L].transpose(0,1)
    mate=t.arange(8,device=device)^1
    def swap(y):return y.index_select(0,mate)
    def write(name,parts):
        np.save(d/(name+'.npy'),old.bits(t.cat(parts)))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        if inputs is None:
            h=list(bf(a.load('prefix25')).split(8))
            meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,len(rows),8)]
            known={j:g.NAMES.index(v) for j,v in anchors.items()}
        else:
            h,meta=inputs(net,old,t,log)
            known={}
        ends=[v[:,-1].clone()[None].expand(L,-1,-1) for v in h]
        km=t.tensor(key,device=device)[:,:,None,:,None,None]
        vm=t.tensor(value,device=device)[:,:,None,:,None,None]
        loc=np.zeros((len(rows),64),bool)
        for r,x in enumerate(rows):loc[r,np.array(x['spans']['N'])+64-len(x['ids'])]=True
        need(np.array_equal(loc[::2],loc[1::2]),'aligned noun')
        noun=t.from_numpy(loc).cuda();np.save(d/'noun.npy',loc)
        for l in range(25,40):
            fields={}
            def store(name,v):fields.setdefault(name,[]).append(v.contiguous().clone())
            with net.block(l) as layer:
                if l==34:
                    mod=layer.mlp
                    np.savez(d/'unit.npz',gate=old.bits(mod.gate_proj.weight[9998]),up=old.bits(mod.up_proj.weight[9998]),
                             down=old.bits(mod.down_proj.weight[:,9998]))
                if capture and l<=33:
                    att=layer.self_attn
                    np.savez(d/f'w{l}.npz',V=old.bits(att.v_proj.weight[128:256]),O=old.bits(att.o_proj.weight[:,640:1280]))
                if extra is not None:extra.start(t,l,layer)
                for j,(mask,rot) in enumerate(meta):
                    att=layer.self_attn
                    raw=h[j];Y=ends[j]
                    if l!=39:h[j]=old.apply(layer,raw,mask,rot)
                    Q,K,V=net.qkv(layer,raw,rot)
                    q1,k1,v1=net.qkv(layer,pack(Y),tuple(c[:,-1:].expand(-1,64,-1) for c in rot))
                    if capture and l<=33:
                        nmap=noun[j*8:j*8+8]
                        store('noun_input',layer.input_layernorm(raw)[nmap])
                        store('noun_v',V[:,5][nmap])
                        store('k',K[:,5]);store('v',V[:,5]);store('q',Q[:,5:10,-1])
                    if extra is not None:extra.context(t,l,j,raw,Q,K,V,mask)
                    def compact(z):return z[:,:,:L].permute(2,0,1,3)
                    q1,k1,v1=map(compact,(q1,k1,v1))
                    parts=[]
                    for beg in range(0,L,8):
                        last=min(beg+8,L);s=slice(beg,last)
                        def mix(z,u,scope):
                            out=t.where(scope[l,s],swap(z)[None],z[None])
                            out[:,:,:,-1]=u[s]
                            return out
                        keys=mix(K,k1,km);vals=mix(V,v1,vm)
                        if extra is not None:extra.mix(t,l,j,beg,last,keys,vals)
                        qx=q1[s].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,keys.flatten(0,1),vals.flatten(0,1),
                            attn_mask=mask.repeat(last-beg,1,1,1),scale=att.scaling)
                        parts.append(o[:,:,-1].reshape(last-beg,8,5120).contiguous())
                    heads=t.cat(parts)
                    if capture and l<=33:store('out',heads[0,:,640:1280])
                    if extra is not None:extra.outputs(t,l,j,heads)
                    R=pack(Y)+att.o_proj(pack(heads))
                    mid=layer.post_attention_layernorm(R)
                    if l==34:
                        store('X',mid[:,:L])
                        G=mod.gate_proj(mid);U=mod.up_proj(mid)
                        store('gate',G[:,:L,9998]);store('up',U[:,:L,9998])
                        if extra is not None:extra.product(t,l,j,mid,G,U,mod)
                        z=mod.act_fn(G)*U
                        store('z',z[:,:L,9998])
                        M=mod.down_proj(z)
                    else:M=layer.mlp(mid)
                    ends[j]=unpack(R+M).contiguous()
                out=t.cat(ends,1).transpose(0,1)
                if known:
                    need(np.array_equal(old.bits(out[:,list(known)]),a.load('last'+str(l+1))[:,list(known.values())]),'anchor '+str(l))
                if extra is not None:extra.end(t,l,out,old)
                if l in (33,39):np.save(d/f'last{l+1}.npy',old.bits(out))
                for name,parts in fields.items():write((str(l)+'_' if l!=34 else '')+name,parts)
                del fields
                log('B'+str(l),l-24,16)
        result=[]
        for j,x in enumerate(out.transpose(0,1)):
            v=[]
            for y in x.split(64):
                logits=net.logits(t.nn.functional.pad(y,(0,0,0,64-len(y))))[:len(y)].float()
                top,ids=logits.topk(2,1)
                scores=t.stack([t.logsumexp(logits[:,c],1) for c in q['design']['choices']],1)
                v.append(t.cat([scores,ids,top,t.logsumexp(logits,1,keepdim=True)],1))
            result.append(t.cat(v).cpu().numpy())
        np.save(d/'scores.npy',np.stack(result,1))
        log('done',16,16)
