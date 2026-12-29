"""Independent semantic contrast and pre-joint three-cell predictions."""
from p4737_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal
from p4738_panel import *
axes=['semantic','permuted','gate','up']
def dirs8(state,rows,d,j):
    v=state.view(-1,2,s.H).mean(1)
    y=np.array([r['gold']for r in rows[::2]])
    def contrast(a):return v[gpu(a==9)].mean(0)-v[gpu(a==0)].mean(0)
    return F.normalize(t.stack([contrast(y),contrast(np.random.default_rng(4738).permutation(y)),d[j],d[3+j]]),dim=1)
def formula(delta):
    a,b,c,d=delta.unbind(-1)
    return t.stack([c*b,a*d,c*b+a*d],-1)
def forecast(fs):
    f=np.load(s.out/'train.npz')
    y=f['delta'].astype(float).reshape(576,-1)
    base=y.mean(0)
    out=dict(mean=base.reshape(4,4))
    for k in (0,8,14):
        pred=krr(f['hs'+str(k)].astype(float),y,fs[k].astype(float)).reshape(576,4,4)
        out['p'+str(k)]=pred
        out['c'+str(k)]=cpu(formula(gpu(pred)))
    save('early',**out,**{'hs'+str(k):v for k,v in fs.items()});seal('early')
    return out
def products(v,ao,d,j):
    un=v+ao
    raw=(un@d.T)/(un.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    return t.stack([F.silu(raw[:,:,j]),raw[:,:,3+j]],-1)
def intervene(h,z,gu,w,j,edge,early):
    labels=['nat','0',*[a+l for a in axes for l in ('P','R')],'J']
    arms=dict(zip(labels,h));g,u=gu[1].T
    for i in [2,3,10]:
        name=labels[i];a,b=gu[i].T
        def fill(l,v):arms[l]=h[i]+(v-z[i,:,j])[:,None]*w[:,j]
        fill(name+'_gate',g*b);fill(name+'_up',a*u);fill(name+'_both',g*u)
        for key,ix in [('act',[32+j]),('group',[n for n in range(32)if n!=j]),('activity',[32+n for n in range(32)if n!=j])]:
            arms[name+'_'+key]=h[i]+(z[1,:,ix]-z[i,:,ix])@w[:,ix].T
    fill('true',a*b)
    arms['round']=arms['J_both']+(z[i,:,j]-g*u)[:,None]*w[:,j]
    de=gpu(early['p14'][:,0].astype('float32'))
    for key,v in [('mean',gpu(early['mean'][0].astype('float32')).expand_as(de)),('three',edge[:,0]),('wrong',de.roll(-2,0)),
                  *[(str(k),gpu(early['p'+str(k)][:,0].astype('float32'))) for k in [0,8,14]]]:
        dg,du=(v[:,:2]+v[:,2:]).T
        fill('both'+key,(g+dg)*(u+du))
        if key in ('14','three'):
            fill('g'+key,(g+dg)*u);fill('u'+key,g*(u+du))
    for jx,key in enumerate(axes):
        p0=2+2*jx
        base=z[p0,:,j]+z[p0+1,:,j]-z[1,:,j]
        fill(key+'add',base)
        for n,x in zip('ABC',formula(edge[:,jx]).T):fill(key+n,base+x)
    return list(arms),t.stack(list(arms.values()))
@t.no_grad()
def run(doc):
    D=doc['model']['blocks'];at=D-6;heads=doc['model']['heads']
    m=read(old37/s.tag/'meta.json');j=m['unit']
    disc=np.load(P/'p4732'/s.tag/'discover.npz')
    idx=gpu(np.r_[disc['ix'][:32],disc['active']])
    old=np.load(old37/s.tag/'map.npz');chosen=old['chosen']
    assert (cpu(idx)==old['idx']).all() and len(set(cpu(idx)))==64
    d=readrows(at,doc['units']);chk={}
    for stage in ['train','rows']:
        test=stage=='rows';rows=doc[stage]
        x,p=runner.inputs([r['ids']for r in rows]);ii=ar(len(p));fs={}
        span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
        for k in range(at+1):
            if k in (0,8,14):fs[k]=cpu(features(x,p,rows))
            if k==14:
                if test:
                    early=forecast(fs);s.log('early sealed',55)
                h=x[ii,p][None].expand(2,-1,-1).clone()
            with s.layers(k)as(b,):
                _,_,mem=capture(b,x,p,k,d,heads)
                if k>=14:
                    prev=h
                    joint=prev[-1:] if k==at else None
                    if k==at:prev=prev[:-1]
                    h,ao,z=masked(b,mem,p,prev,span,int(chosen[k,0]),heads,idx)
                    if k==at-2:
                        if not test:
                            axes0=dirs8(x[ii,p],rows,d,j)
                            save('axes',v=axes0,natural=x[ii,p],idx=idx,chosen=chosen)
                        dx=h[0]-h[1];alpha=dx@axes0.T
                        proj=alpha.T[:,:,None]*axes0[:,None]
                        offset=t.stack([proj,dx-proj],1).flatten(0,1)
                        chk[stage+'sum']=float(abs(offset[::2]+offset[1::2]-dx).max())
                        chk[stage+'norm']=float(abs(axes0.norm(dim=1)-1).max())
                        h=t.cat([h,h[1]+offset,h[:1]])
                        save(stage+'_split',alpha=alpha,norm=dx.norm(dim=1),projection=x[ii,p]@axes0.T)
                    if k==at:
                        gu=products(prev,ao,d,j)
                        edge=(gu[2:]-gu[1]).transpose(0,1).reshape(len(p),4,4)
                        chk[stage+'native']=float(abs(h[0]-x[ii,p]).max())
                        if not test:
                            chk['prior']=float(abs(z[[0,1,8,9],:,j]-gpu(old['z'][[0,1,2,3],:576,j])).max())
                            save('train',delta=edge,gu=gu,z=z[:,:,j],**{'hs'+str(k0):f for k0,f in fs.items()});seal('train')
                        else:
                            perm=edge.clone();perm[:,:,[0,2]]=edge.roll(-2,0)[:,:,[0,2]]
                            save('three',value=formula(edge),wrong=formula(perm),edge=edge,gu=gu[1:],z=z[1:,:,j]);seal('three')
                            s.log('three sealed before joint',73)
                            hj,aj,zj=masked(b,mem,p,t.cat([prev[:1],joint]),span,int(chosen[k,0]),heads,idx)
                            gu=t.cat([gu,products(joint,aj[1:],d,j)]);z=t.cat([z,zj[1:]]);h=t.cat([h,hj[1:]])
                            chk['product']=float(abs(gu.prod(-1)-z[:,:,j]).max())
                            w=b.mlp.down_proj.weight[:,idx]
                            save('map',gu=gu,z=z,j=np.array(j),W=w,pos=p)
                            labels,y=intervene(h,z,gu,w,j,edge,early)
                    del mem
            s.log(stage+' B'+str(k),int(37*(k+1)/(at+1))+37*int(test))
        del h,prev,fs
        if not test:del x
        assert max(chk.values())<.01,chk
    for k in range(at+1,D):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,ii>=0,True)
            for chunk in y.split(5):step(b,kv,chunk,p)
            del kv
        s.log('late B'+str(k),74+4*(k-at))
    chk['natural']=float(abs(last_score(x[ii,p])-last_score(y[0])).max())
    for l in ['true','round']:chk[l]=float(abs(last_score(y[10])-last_score(y[labels.index(l)])).max())
    write(s.out/'audit.json',chk);assert max(chk.values())<.01,chk
    write(s.out/'arms.json',labels);del x
    t.cuda.empty_cache();full(y)
def go(tag):
    check_write(R,6<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4738);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4738,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
