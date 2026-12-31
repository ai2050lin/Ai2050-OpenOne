"""P4758. Natural next-token competition. Pure interaction removed before nonlinear downstream recomputation."""
from p4755_retry import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,Cache,Prefix,advance
from p4758_predict import *
def length(a):return a.norm(dim=-1,keepdim=True)
def match(x,y):return x*length(y)/length(x).clamp_min(1e-12)
def choose(b,z,j,h,recv):
    ix=ar(N)
    delta=(z-z[ix^1]-z[ix^2]+z[ix^3])*.25
    word=(z+z[ix^1]-z[ix^2]-z[ix^3])*.25
    scene=(z-z[ix^1]+z[ix^2]-z[ix^3])*.25
    old=np.load(prior57/s.tag/f'pred{j}.npz')
    chosen,active,new=[gpu(old[k])for k in ('chosen','ctrl','new')]
    w=b.mlp.down_proj.weight
    W=w[:,chosen]
    truth=cpu(delta[:,chosen])
    rec=cpu(recv)
    y=[fit(list(a),truth)for a in h]+[fit(list(h[-1])+[rec],truth)]
    p=s.out/f'forecast{j}.npz'
    np.savez(p,rec=rec,y=y,chosen=cpu(chosen),active=cpu(active),new=cpu(new),W=cpu(W),truth=truth)
    write(s.out/f'lock{j}.json',dict(sha=sha(p),when=time.strftime('%F %T')))
    a=delta[:,chosen]@W.T
    ctl,alt=[match(delta[:,g]@w[:,g].T,a)for g in (active,new)]
    wo,sc=[match(d[:,chosen]@W.T,a)for d in (word,scene)]
    p0,p8,p14,pr=[gpu(v)@W.T for v in y]
    sh=match(gpu(rotate(y[-1]))@W.T,pr)
    rand=match(t.randn_like(gpu(y[-1]))@W.T,pr)
    zero=t.zeros_like(a)
    check=max(float(((length(q)-length(r)).abs()/(1+length(r))).max())for q,r in
        [(ctl,a),(alt,a),(wo,a),(sc,a),(sh,pr),(rand,pr)])
    assert check<1.e-4,check
    stack=t.stack([a,ctl,alt,wo,sc,p0,p8,p14,pr,sh,rand],1)
    np.savez(s.out/f'gram{j}.npz',gram=cpu(stack@stack.transpose(1,2)),error=check)
    edits=t.stack([zero,-a if j==s.stages[0]else zero,-a if j==s.stages[1]else zero,-a,-ctl,-alt,-wo,-sc,-2*a,-a,
                   p0-a,p8-a,p14-a,pr-a,.5*pr-a,2*pr-a,-pr-a,sh-a,rand-a,.5*sh-a,.5*rand-a,2*sh-a,2*rand-a,-sh-a,-rand-a])
    assert len(A)==len(edits)
    return edits
def replay(b,u,kv,ed):
    q=s.W-1;rot=tuple(h[:,q:]for h in s.rot)
    mask=t.ones((1,1,1,q+1),dtype=t.bool,device='cuda')
    for j,v in enumerate(u.view(-1,s.H).split(128)):
        ids=ar(len(v))+128*j
        def hook(m,i,o):
            y=o[:,0]+ed.view(-1,s.H)[ids]
            y[ids//N==9]-=ed[3,ids[ids//N==9]%N]
            return y[:,None]
        hooks=[]if ed is None else [b.mlp.down_proj.register_forward_hook(hook)]
        try:v.copy_(b(v[:,None],position_embeddings=rot,attention_mask=mask,past_key_values=Prefix(kv,ids%N,q),use_cache=False)[:,0])
        finally:
            for z in hooks:z.remove()
def compete(u,head,answers):
    # Gather all vocabulary competitors, including unknown tokens.
    out=[]
    for j,block in enumerate(u.transpose(0,1).split(12)):
        y=s.net.model.norm(block.contiguous())@head.T
        top,ids=y.topk(12,dim=-1)
        logits=y[:,:,s.colid]
        lp=y.log_softmax(-1)
        kl=((lp[:,:1]-lp)*lp[:,:1].exp()).sum(-1)
        a=answers[12*j:12*j+len(block)]
        val=y.gather(2,a[:,None].expand(-1,len(u),-1))
        rank=(y>val.max(-1).values[:,:,None]).sum(-1)+1
        y.scatter_(2,a[:,None].expand(-1,len(u),-1),-t.inf)
        margin=val.max(-1).values-y.max(-1).values
        out.append([cpu(q.transpose(0,1))for q in [top,ids,logits,kl,rank,margin,lp.logsumexp(-1),lp.gather(2,a[:,None].expand(-1,len(u),-1))]])
    return {name:np.concatenate(v,axis=1)for name,v in zip(['top','ids','logits','kl','rank','margin','norm','answerlp'],zip(*out))}
def generate(doc,edits,selection,first):
    # Three natural tokens on unseen frame, changing only final prompt-position writes.
    idx=np.tile(test,3)
    arms=np.r_[np.zeros(len(test),int),np.full(len(test),3),np.array(choices)[selection[test]]]
    batch=[doc['rows'][i]['ids']+[int(first[a,i])]for a,i in zip(arms,idx)]
    q=len(batch[0])-2
    D=doc['model']['blocks']
    for step in range(2):
        x,_=runner.inputs(batch)
        for j in range(D):
            with s.layers(j)as(b,):
                if j not in edits:advance(b,x)
                else:
                    vec=gpu(edits[j][arms,idx])
                    for n,h in enumerate(x.split(32)):
                        def patch(m,i,o):
                            mod=o.clone();mod[:,q]+=vec[n*32:n*32+len(h)]
                            return mod
                        hook=b.mlp.down_proj.register_forward_hook(patch)
                        try:h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
                        finally:hook.remove()
                    del vec
            if j%8==0:s.log('greedy'+str(step+2)+' B'+str(j),76+step*11+j*11//D)
            if t.cuda.mem_get_info()[0]<3500*2**20:t.cuda.empty_cache()
        head=s.load('lm_head.weight')
        nex=t.cat([(s.net.model.norm(a[:,-1])@head.T).argmax(-1)for a in x.split(64)])
        for row,v in zip(batch,cpu(nex)):row.append(int(v))
        del head,x
        t.cuda.empty_cache()
    write(s.out/'free.json',dict(rows=idx.tolist(),arms=arms.tolist(),tokens=[v[-3:]for v in batch]))
@t.no_grad()
def work(doc):
    rows=doc['rows'];D=doc['model']['blocks'];s.stages=doc['layers']
    s.colid=gpu([v[0]for v in doc['cols']])
    x,_=runner.inputs([r['ids']for r in rows])
    answers=gpu([r['target']for r in rows])
    pos=gpu([r['scene']for r in rows]);ix=ar(N)
    points=sorted(set([0,4,8,14,20,*s.stages,D-1,D]))
    checks=[];h=[];saved={}
    for j in range(D+1):
        if j in points:
            states=t.stack([x[ix,pos],x[ix,pos+1],x[:,-6],x[:,-1]])
            arr=cpu(states)
            np.save(s.out/f'h{j}.npy',arr)
            if j in (0,8,14):h.append(arr)
            np.save(s.out/f'lens{j}.npy',cpu(s.net.model.norm(x[:,-1])@s.head.T))
            del states
        if j==D:break
        with s.layers(j)as(b,):
            if j<s.stages[0]:advance(b,x)
            else:
                if j==s.stages[0]:u=x[:,-1][None].expand(len(A),-1,-1).contiguous()
                pairs=[];zz=[]
                for v in x.split(32):
                    ca=Cache()
                    hook=b.mlp.down_proj.register_forward_pre_hook(lambda m,i:zz.append(i[0][:,-1].clone()))
                    try:v.copy_(b(v,position_embeddings=s.rot,past_key_values=ca,use_cache=False))
                    finally:hook.remove()
                    pairs.append(ca.full)
                kv=tuple(t.cat(g)for g in zip(*pairs));del pairs
                ed=None
                if j in s.stages:
                    z=t.cat(zz)
                    np.save(s.out/f'z{j}.npy',cpu(z))
                    ed=choose(b,z,j,h,u[3])
                    saved[j]=cpu(ed)
                    del z
                replay(b,u,kv,ed)
                checks.extend([float((u[0]-x[:,-1]).abs().max()),float((u[9]-u[0]).abs().max())])
                assert max(checks)<.03,(j,max(checks))
                del kv,ed,zz
        if t.cuda.mem_get_info()[0]<3500*2**20:t.cuda.empty_cache()
        s.log('B'+str(j),int(66*(j+1)/D))
    del x
    t.cuda.empty_cache()
    head=s.load('lm_head.weight')
    calibration=compete(u[:,gpu(tr)],head,answers[gpu(tr)])['margin']
    est,selection=policy(h[-1],calibration)
    p=s.out/'selection.npz'
    np.savez(p,training=calibration,estimated=est,pick=selection)
    write(s.out/'decision.json',dict(sha=sha(p),when=time.strftime('%F %T')))
    s.log('full',70)
    results=compete(u,head,answers)
    np.savez(s.out/'output.npz',**results)
    checks.append(float(abs(results['logits'][0]-np.load(s.out/f'lens{D}.npy')).max()))
    assert max(checks)<.03,max(checks)
    del u,head
    t.cuda.empty_cache()
    generate(doc,saved,selection,results['ids'][:,:,0])
    write(s.out/'audit.json',dict(checks=checks,peak=max(checks),points=points))
def go(tag):
    check_write(R,14<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4758);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4758,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);t.cuda.empty_cache();s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
