"""B24 intervention with exact natural-state and prefix checks; native BF16."""
from p4467_swap import np,nat,read,save,D,need,sh,ARMS,pair,parent
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    log=loggers(D,1800)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    t.manual_seed(4440)
    rt=read(D/'runtime.json');rt['seed']=4440;save(D/'runtime.json',rt)
    old.log=log;old.t=t
    rows=q['cases'][128:];mapping=pair(rows)
    np.save(D/'donors.npy',mapping)
    donor=t.tensor(mapping,device='cuda')
    choices=q['design']['choices']
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        inputs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        meta=[x[1:] for x in inputs];hs=[x[0] for x in inputs]
        del inputs
        ar=t.arange(8,device='cuda')[:,None]
        def verify(l):
            observed=t.cat([x[ar,pos] for x,(_,_,pos) in zip(hs,meta,strict=True)])
            need(np.array_equal(old.bits(observed),sh.field(l,nat.D,'main')),'natural hs'+str(l))
        def write(key,table):
            np.savez(D/(key+'.npz'),**{k:old.bits(v) for k,v in table.items()})
        def end(xs):return t.cat([v[:,-1] for v in xs])
        verify(0)
        for l in range(24):
            with net.block(l) as layer:
                hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,meta,strict=True)]
            verify(l+1)
            if l%4==3:log('replay',l+1,136)
        incoming=end(hs)
        with net.block(24) as layer:
            outputs=[];post=[];mlp=[]
            def att(_,args,out):outputs.append(out[:,-1].clone())
            def res(_,args):post.append(args[0][:,-1].clone())
            def ff(_,args,out):mlp.append(out[:,-1].clone())
            with layer.self_attn.o_proj.register_forward_hook(att),layer.post_attention_layernorm.register_forward_pre_hook(res),layer.mlp.down_proj.register_forward_hook(ff):
                hs=[old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(hs,meta,strict=True)]
            verify(25)
            A=t.cat(outputs);M=t.cat(mlp);R=t.cat(post);H=end(hs)
            need(t.equal(incoming+A,R) and t.equal(R+M,H),'native composition')
            def forward(x):
                return t.cat([layer.mlp(layer.post_attention_layernorm(v[:,None].expand(-1,64,-1).contiguous()))[:,-1].clone()
                              for v in x.split(8)])
            need(t.equal(forward(R[donor]),M[donor]),'donor MLP')
            alt=incoming+A[donor]
            response=forward(alt)
            fields=dict(base=H,att=alt+M,mlp=R+M[donor],writes=alt+M[donor],recalc=alt+response,
                        pre=(incoming[donor]+A)+M,all=H[donor])
            write('B24',dict(incoming=incoming,attention=A,post=R,mlp=M,recomputed=response))
            write('hs25',fields)
        log('swap',25,136)
        for l in range(25,40):
            with net.block(l) as layer:
                nexts={};checks=[];units={}
                for name in ARMS:
                    endings=[];sub=[];zs=[]
                    def get(_,args):zs.append(args[0][:,-1,9998].clone())
                    hook=layer.mlp.down_proj.register_forward_pre_hook(get) if l==34 else None
                    try:
                        for x,v,(mask,rot,_) in zip(hs,fields[name].split(8),meta,strict=True):
                            inp=x if name=='base' else x.clone()
                            if name!='base':inp[:,-1]=v
                            out=old.apply(layer,inp,mask,rot)
                            if name=='base':sub.append(out)
                            else:checks.append((out[:,:-1]==natural[len(endings)][:,:-1]).all())
                            endings.append(out[:,-1].clone())
                    finally:
                        if hook is not None:hook.remove()
                    if name=='base':natural=sub
                    if l==34:units[name]=t.cat(zs)
                    nexts[name]=t.cat(endings)
                need(t.stack(checks).all().item(),'prefix unchanged')
                hs=natural;fields=nexts
                verify(l+1)
                if l==34:
                    with np.load(nat.D/'main_B34.npz') as file:
                        need(np.array_equal(old.bits(units['base']),file['product'][:,9998]),'z9998')
                    write('z9998',units)
                write('hs'+str(l+1),fields)
                log('post'+str(l),25+7*(l-24),136)
        original=np.load(nat.D/'main_logits.npy',mmap_mode='r')
        for idx,(name,X) in enumerate(fields.items()):
            scores=[];raw=[]
            for i,x in enumerate(X.split(64)):
                logits=net.logits(x)
                if name=='base':need(np.array_equal(old.bits(logits),original[i*64:i*64+64]),'full logits')
                y=logits.float();top,ids=y.topk(2,1)
                hue=t.stack([t.logsumexp(y[:,g],1) for g in choices],1)
                scores.append(t.cat([hue,ids,top,t.logsumexp(y,1,keepdim=True)],1).cpu().numpy())
                raw.append(y[:,sum(choices,[])].cpu().numpy())
            np.savez(D/(name+'.npz'),scores=np.concatenate(scores),raw=np.concatenate(raw))
        log('done',136,136)
