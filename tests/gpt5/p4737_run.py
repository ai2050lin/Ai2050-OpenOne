"""Fixed B32/B24 projection factorial, group clamping and calibrated rescue."""
from p4737_forecast import *
from p4735_run import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,Cache,save,features,full,F,readrows,capture,seal
def masked(b,kv,p,h,span,head,nheads,idx):
    # arm 0 natural; all others keep the NR cut on the same head
    parts=[];aa=[];zz=[];e=len(h)
    for ix in ar(len(p)).split(24):
        pos=p[ix].repeat(e);ids=ix.repeat(e);n=len(ix)
        mask=(ar(s.W)<=pos[:,None])[:,None,:].expand(-1,nheads,-1).clone().view(e,n,nheads,s.W)
        mask[1:,:,head]&=~span[ix]
        hooks=[b.self_attn.o_proj.register_forward_hook(lambda m,x,y:aa.append(y[:,0].view(e,n,-1))),
               b.mlp.down_proj.register_forward_pre_hook(lambda m,x:zz.append(x[0][:,0].view(e,n,-1)[:,:,idx]))]
        try:
            v=b(h[:,ix].reshape(-1,1,s.H),position_embeddings=tuple(z[0,pos][:,None]for z in s.rot),
                attention_mask=mask.view(-1,nheads,1,s.W),past_key_values=Cache(kv,ids,pos),use_cache=False)
        finally:
            for hk in hooks:hk.remove()
        parts.append(v[:,0].reshape(e,n,-1))
    return t.cat(parts,1),t.cat(aa,1),t.cat(zz,1)
def split(h,v,chk):
    dx=h[0]-h[1];alpha=dx@v;P=alpha[:,None]*v;R=dx-P
    a=alpha.abs()[:,None];S=F.normalize(R,dim=1)*a
    changes=dict(P=P,R=R,PR=dx,S=S,PS=P+S,mP=-P,mS=-S,mR=-R,mPR=-dx,PmS=P-S,mPS=S-P,mPmS=-P-S)
    for j in range(4):
        u=t.randn_like(dx);u=F.normalize(u-(u@v)[:,None]*v,dim=1)*a
        changes['rand'+str(j)]=u;changes['reverse'+str(j)]=-u
    chk['matched']=max(float(abs(u.norm(dim=1)-a[:,0]).max())for k,u in changes.items()if k in ('P','S')or k.startswith('rand'))
    chk['orthogonal']=max(float(abs(u@v).max())for k,u in changes.items()if k in ('S','R')or k.startswith('rand'))
    save('project',alpha=alpha,norm=dx.norm(dim=1),axis=v,ratio=a[:,0]/R.norm(dim=1))
    return ['natural','NR',*changes],t.cat([h,h[1]+t.stack(list(changes.values()))])
def arms(names,h,z,W,f,j):
    y=dict(zip(names,h))
    rest=[i for i in range(32)if i!=j];ctrl=[i+32 for i in rest]
    for k in ['P','R','PR','S','PS']:
        i=names.index(k)
        for lab,ids in [('T',[j]),('G',rest),('TG',list(range(32))),('C',ctrl)]:
            y[k+'_'+lab]=h[i]+(z[1,:,ids]-z[i,:,ids])@W[:,ids].T
    col=W[:,j];cut=h[0]-z[0,:,j,None]*col;y['zero']=cut
    for label,val in {'z14':f['p14'][:,0],**{m:f[m]for m in ['raw','fixed','safe','skip','random','shrunk']}}.items():
        y[label]=cut+gpu(val.astype(np.float32))[:,None]*col
    y['true']=cut+z[0,:,j,None]*col
    return list(y),t.stack(list(y.values()))
@t.no_grad()
def run(doc):
    rows=doc['rows'];D=doc['model']['blocks'];at=D-6;heads=doc['model']['heads']
    u=np.load(old36/s.tag/'map.npz');chosen=u['chosen'];disc=np.load(P/'p4732'/s.tag/'discover.npz')
    idx=gpu(np.r_[disc['ix'][:32],disc['active']])
    assert len(set(cpu(idx)))==64 and (cpu(idx[:32])==u['ix']).all()
    dirs=readrows(at,doc['units']);x,p=runner.inputs([r['ids']for r in rows]);ii=ar(len(p))
    span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
    fs={};zz=[];T=[];chk={}
    for k in range(at+1):
        if k in (0,8,14):fs[k]=cpu(features(x,p,rows))
        if k==14:
            f,m=calibrate(s.tag,fs);j=m['unit']
            save('forecast',**f,**{'hs'+str(l):g for l,g in fs.items()});seal('forecast')
            write(s.out/'meta.json',m)
            h=x[ii,p][None].expand(2,-1,-1).clone();s.log('forecast sealed',24)
        with s.layers(k)as(b,):
            _,_,mem=capture(b,x,p,k,dirs,heads)
            if k>=14:
                prev=h
                h,ao,z=masked(b,mem,p,prev,span,int(chosen[k,0]),heads,idx)
                del mem
                if k==at-2:
                    names,h=split(h,F.normalize(dirs[3+j],dim=0),chk)
                    T.append(h@dirs[3+j])
                if k>=at-1:
                    T.append(ao@dirs[3+j])
                    if k==at-1:T.append((h-prev-ao)@dirs[3+j])
                if k==at:
                    un=prev+ao;g=(un@dirs.T)/(un.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
                    chk['native']=float(abs(h[0]-x[ii,p]).max())
                    chk['activation']=float(abs(F.silu(g[:,:,:3])*g[:,:,3:]-z[:,:,:3]).max())
                    w=b.mlp.down_proj.weight[:,idx]
                    save('map',g=g,z=z,T=t.stack(T),idx=idx,chosen=chosen,W=w,position=p,names=np.array(names))
                    labels,y=arms(names,h,z,w,f,j)
                    # Pair target-responsive and clamped/group-clamped trajectories with exactly the same PR.
                    branch=['PR','PR_T','PR_G','PR_TG','PR_C']
                    fixed=y[[labels.index(l)for l in branch]].clone()
                    del prev,ao,h,z
        s.log('B'+str(k),int(62*(k+1)/(at+1)))
    late=[]
    for k in range(at+1,D):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,ii>=0,True)
            # clamp each layer MLP to the first (PR) path; leave all attention dynamic
            step(b,kv,fixed,p,'mlp')
            writes=[]
            hook=b.mlp.register_forward_hook(lambda mod,args,out:writes.append(out[:,0].view(len(branch),-1,s.H)))
            try:
                state=y[[labels.index(l)for l in branch]]
                step(b,kv,state,p)
            finally:hook.remove()
            late.append(t.cat(writes,1))
            for chunk in y.split(5):step(b,kv,chunk,p)
            chk['late'+str(k)]=float(abs(state-y[[labels.index(l)for l in branch]]).max())
            del kv
        s.log('late B'+str(k),62+6*(k-at))
    chk['replay']=float(abs(last_score(fixed[0])-last_score(y[labels.index('PR')])).max())
    chk['natural']=float(abs(last_score(x[ii,p])-last_score(y[0])).max())
    chk['true']=float(abs(last_score(y[0])-last_score(y[labels.index('true')])).max())
    write(s.out/'audit.json',chk);assert max(chk.values())<.01,chk
    save('late',W=t.stack(late),names=np.array(branch))
    labels+=['late_'+l for l in branch[1:]];y=t.cat([y,fixed[1:]])
    write(s.out/'arms.json',labels)
    del x,late,fixed
    t.cuda.empty_cache();full(y)
def go(tag):
    check_write(R,6<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4737);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4737,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
