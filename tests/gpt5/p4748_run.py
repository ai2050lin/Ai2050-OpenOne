"""P4748. Real write source x receiver x cache, held-out predictions and matched aliases."""
from p4747_run import *
from p4748_panel import *
from p4748_panel import match
from p4747_run import shallow
arms=[str(a)+str(b)+w for b in (0,1)for a in (0,1)for w in ('F','0','1')]+['mean','embed','common','X','shuffle','Z','shift']
alias=['free','damage','own','true','other','rand','reverse','halfTrue','halfOther']
def chain(k):
    rows=read(prev/(k+'.json'));s.cols=rows['cols'];s.init_scores()
    window=windows[k][0];start=min(window);depth=describe(k)['blocks']
    rows=rows['rows'][:N]
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(N);u=x.clone()
    mask=gpu([[j in r['N']for j in range(s.W)]for r in rows])
    null=t.full_like(ii,-1);acc=t.zeros_like(x[:,0]);diag=[]
    pred=np.load(s.out/'pred.npy',mmap_mode='r')
    truth=np.load(prior/k/'energy.npz')['changes']
    check={};replay=[];wr=[]
    for j in range(depth):
        if j==8:
            u=t.where(mask[:,:,None],u,x);del acc
            check['mask']=max(diag);assert max(diag)<.01
        with s.layers(j)as(b,):
            if j<8:shallow(b,x,u,mask,acc,None,null,None,diag)
            elif j<start:advance(b,x);advance(b,u)
            else:
                if j==start:
                    states=[t.stack([z[ii,p] for z in (x,u)for _ in range(3)])for _ in range(2)]
                    states[1]=t.cat([states[1],u[ii,p][None].repeat(len(arms)-12,1,1)])
                for c,batch in enumerate((x,u)):
                    state=states[c];pre=batch[ii,p];_,_,kv=natural(b,batch,p,ii>=0,True)
                    post=batch[ii,p]
                    if j in window:
                        l=window.index(j)
                        # Recompute unconstrained arms. Frozen increments are simultaneous, from old natural runs.
                        temp=state[::3][:2].contiguous()
                        step(b,kv,temp,p);state[0]=temp[0];state[3]=temp[1]
                        w,z=gpu(truth[2*l:2*l+2])
                        wr.append(measure(post-pre,[w,z][c]))
                        for a in [1,4]:state[a]+=w;state[a+1]+=z
                        if c:
                            m,e,co,de,zz=gpu(pred[:,l].copy())
                            xx=co+de
                            for a,y in enumerate([m,e,co,xx,co+de[ii^4],zz,z+(xx-zz)],6):state[a]+=y
                    else:step(b,kv,state,p)
                    replay.append(measure(state[3*c],post));del kv
        log('main B'+str(j),int(63*(j+1)/depth))
    st=t.cat(states)
    check.update(writes=max(wr),replay=max(replay),direct=measure(last_score(x[ii,p]),last_score(st[0])),
        blocked=measure(last_score(u[ii,p]),last_score(st[9])),clamp=measure(last_score(st[[0,9]]),last_score(st[[1,11]])))
    write(s.out/'audit.json',check)
    assert max(check.values())<.01,check
    del states,x,u,batch,state
    t.cuda.empty_cache();record(st,'chain')
    sc=np.load(s.out/'chain.npz')['logits']
    check['prior']=float(abs(sc[[0,9,10]]-np.load(prior/k/'chain.npz')['logits'][[0,16,18]]).max())
    write(s.out/'audit.json',check);assert max(check.values())<.01,check
    log('scored',65)
def identity(k,doc):
    rows=doc['rows'];window=windows[k][0];m=len(rows)//2;ii=ar(m)
    s.cols=doc['cols'];s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows]);depth=describe(k)['blocks']
    cache=[];deltas=[];last=p[-m:]
    take=ar(len(rows))>=m
    for j in range(depth):
        with s.layers(j)as(b,):
            if j<min(window):advance(b,x)
            else:
                pre=x[ii+m,last]
                if j==min(window):initial=pre.clone()
                _,_,kv=natural(b,x,p,take,True)
                if j in window:
                    deltas.append(x[ii+m,last]-pre);cache.append(None)
                else:cache.append(tuple(a.cpu()for a in kv))
                del kv
        log('third B'+str(j),65+int(22*(j+1)/depth))
    final=x[ar(len(rows)),p];del x
    cal=cpu(last_score(final[:m]));pairs,score=match(k,doc,cal)
    save('match',pairs=pairs,score=score,cal=cal);seal('match')
    record(final[None],'natural')
    r,w=(gpu(pairs.clip(min=0)).repeat_interleave(2,0)*2+(ii%2)[:,None]).T
    state=initial[None].repeat(len(alias),1,1);costs=[]
    for j in range(min(window),depth):
        if j in window:
            v=deltas[window.index(j)];bad=v[r];true=v-bad
            length=true.norm(dim=1,keepdim=True)
            fit=lambda z:F.normalize(z,dim=1)*length
            u=fit(v[ii^1]-v[r^1]);o=fit(v[w^1]-v[r^1]);a=fit(t.randn_like(true))
            for l,q in enumerate([v,bad,v,bad+u,bad+o,bad+a,bad-u,bad+.5*u,bad+.5*o]):state[l]+=q
            costs.append(cpu(t.stack([z.norm(dim=1)for z in [true,u,o,a]])))
        else:
            with s.layers(j)as(b,):
                kv=tuple(a.cuda()for a in cache[j-min(window)])
                step(b,kv,state,last);del kv
        log('third replay B'+str(j),87+int(10*(j+1-min(window))/(depth-min(window))))
    v=np.stack(costs);save('writes',w=t.stack(deltas),lengths=v)
    q=(pairs>=0).all(1).repeat(2)
    check=read(s.out/'audit.json')
    check['length']=float(np.max(abs(v[:,1:,q]/v[:,:1,q]-1)))
    check['third']=measure(last_score(state[0]),last_score(final[-m:]))
    write(s.out/'audit.json',check)
    assert max(check.values())<.01 and check['length']<.001,check
    record(state,'identity')
@t.no_grad()
def run(doc):
    write(s.out/'arms.json',dict(chain=arms,identity=alias))
    chain(s.tag)
    gc.collect();t.cuda.empty_cache()
    identity(s.tag,doc)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert sha(R/tag/'pred.npy')==read(R/tag/'prediction.json')['sha']
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4748);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4748,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
