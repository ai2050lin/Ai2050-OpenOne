"""Fixed T=three cells, empirical head-to-gate path and last-position factorial interventions."""
from p4733_panel import *
from p4732_run import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,Cache,save,features,fit,full,F
def readrows(at,ix):
    root=f'model.layers.{at}.'
    norm=s.load(root+'post_attention_layernorm.weight')
    a=root+'mlp.'
    if s.tag=='glm':
        n=s.net.config.intermediate_size
        v=s.load(a+'gate_up_proj.weight',ix+[n+i for i in ix])
    else:v=t.cat([s.load(a+k+'_proj.weight',ix)for k in ['gate','up']])
    return v*norm
def paths(b,x,p,k,ntrain,dirs,heads,at):
    # collect the true o_proj inputs and per-block last-position changes
    out=[];kys=[];vas=[];att=[];zs=[]
    for j in range(0,len(p),32):
        v=x[j:j+32];r=p[j:j+len(v)];idx=ar(len(v));c=Cache()
        hooks=[b.self_attn.o_proj.register_forward_pre_hook(lambda m,a:out.append(a[0][idx,r])),
               b.self_attn.o_proj.register_forward_hook(lambda m,a,y:att.append(y[idx,r]))]
        if k==at:hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,a:zs.append(a[0][idx,r])))
        try:v.copy_(b(v,position_embeddings=s.rot,past_key_values=c if k>=14 else None,use_cache=False))
        finally:
            for hk in hooks:hk.remove()
        if k>=14 and j>=ntrain:kys.append(c.full[0]);vas.append(c.full[1])
    q=t.cat(out).view(len(p),heads,-1)
    O=b.self_attn.o_proj.weight
    proj=(dirs@O).view(6,heads,-1)
    contrib=t.einsum('bhi,chi->bhc',q,proj)
    # RMS of native head write via O Gram, only on the 256 discovery rows
    cols=O.view(s.H,heads,-1).transpose(0,1)
    gram=cols.transpose(1,2)@cols
    mag=t.einsum('bhi,hij,bhj->h',q[:ntrain],gram,q[:ntrain]).clamp_min(1e-10).sqrt()
    cd=contrib[:ntrain].view(32,8,heads,6)
    score=(cd-cd.mean(0)).square().mean((0,1,3)).sqrt()
    h=int(score.argmax());ctrl=int((mag-mag[h]).abs().index_fill(0,gpu([h]),t.inf).argmin())
    return t.cat(att),contrib,(t.cat(kys),t.cat(vas))if kys else None,t.cat(zs)if zs else None,(h,ctrl),t.stack([score,mag/ntrain**.5])
edges=['intact','N','R','NR','control','all','bg']
def replay(b,kv,p,h,ix,masks,nheads,last):
    N,R0,B=masks
    out=[];zs=[];outatt=[]
    for sel in ar(len(p)).split(32):
        pos=p[sel].repeat(len(edges));idx=sel.repeat(len(edges));m=len(sel)
        mask=(ar(s.W)<=pos[:,None])[:,None,:].expand(-1,nheads,-1).clone().view(len(edges),m,nheads,s.W)
        for j,(head,span) in enumerate([(ix[0],N),(ix[0],R0),(ix[0],N|R0),(ix[1],N|R0),(None,N|R0),(ix[0],B)],1):
            if head is None:mask[j]&=~span[sel,None,:]
            else:mask[j,:,head]&=~span[sel]
        rot=tuple(q[0,pos][:,None] for q in s.rot)
        hooks=[]
        if last:
            hooks=[b.mlp.down_proj.register_forward_pre_hook(lambda _,a:zs.append(a[0][:,0].view(len(edges),m,-1))),
                   b.self_attn.o_proj.register_forward_hook(lambda _,a,v:outatt.append(v[:,0].view(len(edges),m,-1)))]
        try:
            y=b(h[:,sel].reshape(-1,1,s.H),position_embeddings=rot,attention_mask=mask.reshape(-1,nheads,1,s.W),past_key_values=Cache(kv,idx,pos),use_cache=False)
        finally:
            for hk in hooks:hk.remove()
        out.append(y.view(len(edges),m,-1))
    return t.cat(out,1),t.cat(zs,1)if last else None,t.cat(outatt,1)if last else None
def interventions(b,h,z,pred,idx,ctrl):
    unit=idx[:3];w=b.mlp.down_proj.weight
    a={};j=ar(len(h[0]))
    def writev(delta,ix=idx):return delta@w[:,ix].T
    t0=z[0][:,unit]
    for i in range(8):
        bit=gpu([(i>>k)&1 for k in range(3)])
        a['cut'+str(i)]=h[0]-writev(t0*bit,unit)
    a['rest']=h[0]-writev(z[0][:,idx[3:]],idx[3:])
    a['all32']=h[0]-writev(z[0][:,idx])
    a['matched']=h[0]-writev(z[0][:,ctrl[:3]],ctrl[:3])
    # Same-genus plant pair, or two parts of same food. Alias paired at offset 2.
    Z=z[0][:,idx];C=(Z+Z[j^1])/2;D=Z-C
    alias=j^2
    def fill(label,target):
        a[label]=a['all32']+writev(target)
    fill('C',C);fill('restore',C+D)
    fill('othername',Z[alias]);fill('wrong',Z[alias^1])
    fill('C_altD',C+D[alias]);fill('C_negD',C-D[alias])
    fill('altC_D',C[alias]+D)
    fill('altC',C[alias])
    # using the template pool only, wholly within training
    for key in ('mean','h0','h8','h14','product'):
        v=pred[key][:,:32]
        fill('pred_'+key,v)
        if key!='mean':
            res=(v-v[j^1])/2
            fill('C_'+key,C+res)
            if key=='h14':
                fill('C_alt14',C+res[alias])
                fill('pred_alt14',v[alias])
    for i,k in enumerate(edges[1:],1):
        a[k]=h[i]
        if k in ['NR','control','all']:
            for label,ids in [('tri',unit),('rest',idx[3:]),('group',idx),('ctrl',ctrl)]:
                a[k+label]=h[i]+writev(z[0][:,ids]-z[i][:,ids],ids)
            a[k+'pred']=h[i]+writev(pred['h14'][:,:32]-z[i][:,idx])
    return a
@t.no_grad()
def run(doc):
    rr=doc['rows'];train=doc['train'];nt=len(train);D=doc['model']['blocks'];at=D-6
    assert nt==256
    tag=s.tag;d=prev/tag
    A=np.load(d/'discover.npz');idx=gpu(A['ix'][:32]);ctrl=gpu(A['active'])
    dirs=readrows(at,A['ix'][:3].tolist())
    assert tag!='qwen' or cpu(idx[:3]).tolist()==[9998,7339,15287]
    x,p=runner.inputs([r['ids']for r in train+rr]);j=ar(len(p))
    v=p[nt:];u=ar(len(v));nheads=doc['model']['heads']
    def mask(key):return gpu([[i in r[key]for i in range(s.W)]for r in rr])
    N,R0=mask('N'),mask('R')
    bg=gpu([[i in range(r['N'][0]-len(r['R']),r['N'][0])for i in range(s.W)]for r in rr])
    assert not (bg&(N|R0)).any()and t.equal(bg.sum(1),R0.sum(1))
    f={};test={};headlist=[];stats=[];H=[];M=[];audit={}
    emb=x[j,p]@dirs.T
    for k in range(at+1):
        if k in (0,8,14):
            f[k]=features(x[:nt],p[:nt],train);test[k]=features(x[nt:],v,rr)
        if k==14:
            pred=fit(f,test,(gpu(A['trainG']),gpu(A['trainU'])),rr)
            state=x[j[nt:],v][None].expand(len(edges),-1,-1).clone()
            s.log('hs14 forecasts sealed',int(64*k/at))
        with s.layers(k)as(b,):
            init=x[j,p]
            a,head,mem,z,chosen,st=paths(b,x,p,k,nt,dirs,nheads,at)
            headlist.append(chosen);stats.append(st);H.append(head)
            if k!=at:M.append((x[j,p]-init-a)@dirs.T)
            if k>=14:
                before=state
                state,az,ao=replay(b,mem,v,state,chosen,(N,R0,bg),nheads,k==at)
                if k==at:
                    audit['replay']=float((state[0]-x[j[nt:],v]).abs().max())
                    audit['discovery']=float((z[:nt,idx]-gpu(A['trainZ'][:,cpu(idx)])).abs().max())
                    un=before+ao
                    rms=(un.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
                    gu=(un@dirs.T)/rms
                    hh=t.stack(H);mm=t.stack(M)
                    exact=(emb+hh.sum((0,2))+mm.sum(0))[nt:]/rms[0]
                    audit['reconstruct']=float(abs(exact-gu[0]).max())
                    audit['product']=float(abs(F.silu(gu[:,:,:3])*gu[:,:,3:]-az[:,:,idx[:3]]).max())
                    save('routes',H=hh,M=mm,emb=emb,rms=rms,gu=gu,edges=np.array(edges),ix=idx,chosen=np.array(headlist),stats=t.stack(stats),prod=az[:,:,idx],down=b.mlp.down_proj.weight[:,idx])
                    states=interventions(b,state,az,pred,idx,ctrl)
                    labels=list(states);y=t.stack(list(states.values()))
                    del states,hh,mm,az,un,ao,before,mem
            s.log('capture B'+str(k),int(66*(k+1)/(at+1)))
    y=t.cat([y,y[7:8].clone(),y[7:8].clone()])
    labels+=['mlp_locked','att_locked']
    # On the cut7 trajectory suppress the natural change of specific downstream writes.
    t.cuda.empty_cache()
    for k in range(at+1,D):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x[nt:],v,u>=0,True)
            old=y[[0,7]].clone()
            for chunk in y.split(6):step(b,kv,chunk,v)
            att=[]
            def collect(mod,args,out):att.append(out[:,0].reshape(2,-1,s.H))
            hook=b.self_attn.o_proj.register_forward_hook(collect)
            try:
                rerun=step(b,kv,old.clone(),v)
            finally:hook.remove()
            audit['suffix'+str(k)]=float(abs(rerun-y[[0,7]]).max())
            att=t.cat(att,1)
            mlp=rerun-old-att
            for name,delta in [('M',mlp),('A',att)]:
                labels.append(str(k)+name)
                y=t.cat([y,(y[7]-delta[1]+delta[0])[None]])
            # correct both cumulative clamps by using each trajectory's own actual writes
            # redo the cumulative trajectories below via independent state, natural clamps
            if k==at+1:locks=old[1:2].repeat(2,1,1)
            def lock(mod,args,out):
                # replace half-batch with natural MLP update or natural attention output
                m=out.shape[0]//2
                if mod is b.mlp:out[:m,0]=mlp[0,sl]
                else:out[m:,0]=att[0,sl]
                return out
            hooks=[m.register_forward_hook(lock)for m in [b.mlp,b.self_attn.o_proj]]
            try:
                for first in range(0,len(v),48):
                    sl=slice(first,first+48)
                    step(b,tuple(q[sl]for q in kv),locks[:,sl],v[sl])
            finally:
                for handle in hooks:handle.remove()
        del kv,att,mlp,rerun,old,chunk,delta
        t.cuda.empty_cache()
        s.log('downstream B'+str(k),66+5*(k-at))
    y[labels.index('mlp_locked')]=locks[0];y[labels.index('att_locked')]=locks[1]
    audit['clean']=float(abs(last_score(y[0])-last_score(x[j[nt:],v])).max())
    audit['restore']=float(abs(last_score(y[0])-last_score(y[labels.index('restore')])).max())
    write(s.out/'audit.json',audit);write(s.out/'arms.json',labels)
    assert max(audit.values())<.01,audit
    del x
    t.cuda.empty_cache()
    full(y)
def go(tag):
    check_write(R,6<<30)
    assert sha(src/'p4733_stream.py')==read(R/'retry3.json')['sha']
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4733);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4733,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
