"""P4739. Main response, cumulative writes and conditional downstream sensitivity."""
from p4738_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal,products
from p4739_panel import *
def targets(tag,S):
    d=old38/tag
    m=np.load(d/'map.npz');gu=m['gu'].astype(float);j=int(m['j'])
    z=m['z'][:,:,j].astype(float);dz=z[10]-z[1]
    dg=gu[10]-gu[1];cross=dg-(gu[2]+gu[3]-2*gu[1])
    ll=center(np.load(d/'scores.npz')['logits'].astype(float))
    D=ll[read(d/'arms.json').index('J_both')]
    return np.c_[dg,dz,S,D,ll[10]-D,cross]
def predict(fs,T):
    d=old38/s.tag;train=np.load(d/'early.npz')
    cap=np.quantile(abs(T[:,2]),.95)
    reg=.25*np.median((T[:,3:14]**2).sum(-1))
    out=dict(mean=T.mean(0),cap=cap,reg=reg)
    for k,X in fs.items():
        x=train['hs'+str(k)].astype(float)
        v=krr(x,T,X.astype(float))
        out['p'+str(k)]=v
        out['hs'+str(k)]=X
        out['dose'+str(k)]=np.clip(v[:,2],-cap,cap)
        a=v[:,3:14]
        out['fit'+str(k)]=np.clip(((a*v[:,25:36]).sum(1)+reg*v[:,2])/((a*a).sum(1)+reg),-cap,cap)
    save('early',**out);seal('early')
    return out
def build(h,z,gu,w,j,half,early,rows):
    # natural, NR, J, attention, MLP, P, R
    a=dict(zip(['nat','NR','J','att','mlp','P','R'],h))
    x=z[:,:,j];g,u=gu[1].T;dg,du=(gu[2]-gu[1]).T
    col=w[:,j];D=h[2]+(x[1]-x[2])[:,None]*col
    a.update(D=D,plus=D+half*col,minus=D-half*col)
    def add(k,q):a[k]=D+q[:,None]*col
    if early is not None:
        cap=float(early['cap'])
        def clip(q):return q.clamp(-cap,cap)
        add('true',x[2]-x[1]);add('gateHeld',g*du);add('upHeld',u*dg)
        add('mean',t.full_like(g,float(early['mean'][2])))
        for k in ['0','8','14']:
            add('z'+k,gpu(early['dose'+k]).float())
            add('fit'+k,gpu(early['fit'+k]).float())
            pg,pu=gpu(early['p'+k][:,:2]).float().T
            add('branches'+k,clip(pg*u+pu*g+pg*pu))
            if k=='14':
                add('g14',clip(pg*u));add('u14',clip(pu*g));add('reverse',-gpu(early['dose14']).float())
        keys=[(r['frame'],r['source'],r['gold'])for r in rows]
        perm=np.arange(len(rows))
        for key in sorted(set(keys)):
            ii=np.array([i for i,q in enumerate(keys)if q==key])
            perm[ii]=np.roll(ii,-1)
        save('control',perm=perm)
        add('wrong',gpu(early['dose14'][perm]).float())
        simple=x[5]+x[6]-2*x[1];a1,b1=(gu[5]-gu[1]).T;a2,b2=(gu[6]-gu[1]).T
        both=simple+a1*b2+a2*b1
        ig,iu=gpu(early['p14'][:,36:38]).float().T
        ext=both+ig*(u+b1+b2)+iu*(g+a1+a2)+ig*iu
        for name,v in [('add',simple),('dual',both),('ext',ext)]:
            add(name,clip(v))
            if name!='ext':add('raw'+name,v)
        for n in [.5,2.]:
            for sign in [1,-1]:a['dose'+str(n*sign)]=D+(n*sign*half)*col
    return list(a),t.stack(list(a.values()))
@t.no_grad()
def run(doc):
    D=doc['model']['blocks'];at=D-6;heads=doc['model']['heads']
    source=old38/s.tag;axes=np.load(source/'axes.npz');v=gpu(axes['v'][0]);idx=gpu(axes['idx']);chosen=axes['chosen']
    old=np.load(source/'map.npz');j=int(old['j']);oz=old['z'][:,:,j].astype(float)
    half=float(np.quantile(abs(oz[10]-oz[1]),.9)/4);d=readrows(at,doc['units']);chk={}
    for stage in ['train','rows']:
        test=stage=='rows';rows=doc[stage]
        x,p=runner.inputs([r['ids']for r in rows]);ii=ar(len(p));fs={};early=None;trace=[]
        span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
        for k in range(at+1):
            if test and k in (0,8,14):fs[k]=cpu(features(x,p,rows))
            if k==14:
                if test:
                    early=predict(fs,T);s.log('early sealed',52)
                h=x[ii,p][None].expand(2,-1,-1).clone()
                ad=t.zeros_like(h[0])
            with s.layers(k)as(b,):
                _,_,mem=capture(b,x,p,k,d,heads)
                if k>=14:
                    prev=h
                    h,ao,z=masked(b,mem,p,prev,span,int(chosen[k,0]),heads,idx)
                    if k<=at-2:
                        da=ao[0]-ao[1];ad+=da;dm=h[0]-h[1]-(prev[0]-prev[1])-da
                        trace.append(t.stack([da@d.T,dm@d.T]))
                    if k==at-2:
                        dx=h[0]-h[1];pr=(dx@v)[:,None]*v
                        delta=t.stack([dx,ad,dx-ad,pr,dx-pr]) if test else dx[None]
                        h=t.cat([h,h[1]+delta])
                    if k==at:
                        gu=products(prev,ao,d,j)
                        w=b.mlp.down_proj.weight[:,idx]
                        chk[stage+'native']=float(abs(h[0]-x[ii,p]).max())
                        chk[stage+'product']=float(abs(gu.prod(-1)-z[:,:,j]).max())
                        if not test:chk['prior_z']=float(abs(z[:,:,j]-gpu(oz[[0,1,10]])).max())
                        labels,y=build(h,z,gu,w,j,half,early,rows)
                        if test:save('map',gu=gu,z=z,j=np.array(j),idx=idx,chosen=chosen,W=w,pos=p,trace=t.stack(trace),half=half)
                    del mem
            s.log(stage+' B'+str(k),int((55 if test else 30)*(k+1)/(at+1))+40*int(test) if not test else 40+int(45*(k+1)/(at+1)))
        assert max(chk.values())<.01,chk
        ids=[labels.index(n)for n in ['D','plus','minus']]
        if test:
            mid=y[ids];tools={'att':mid.clone(),'mlp':mid.clone()}
            delta=mid-mid[:1]
            levels=[last_score(mid)]
            windows=[]
        for k in range(at+1,D):
            with s.layers(k)as(b,):
                _,_,kv=natural(b,x,p,ii>=0,True)
                if test:
                    for key,a in tools.items():step(b,kv,a,p,key)
                    frozen=mid[:1]+delta
                    # one layer clamp with all preceding blocks free
                    snapshots=[]
                    for key in ('att','mlp'):
                        cut=mid.clone();step(b,kv,cut,p,key);snapshots.append(cut)
                    windows.extend(snapshots)
                    if len(windows)>2:
                        for q in windows[:-2]:step(b,kv,q,p)
                for chunk in y.split(4):step(b,kv,chunk,p)
                if test:
                    mid=y[ids];levels.append(last_score(mid))
                del kv
            s.log(stage+' late B'+str(k),(85 if test else 30)+2*(k-at))
        chk[stage+'natural']=float(abs(last_score(x[ii,p])-last_score(y[0])).max())
        if not test:
            ll=cpu(last_score(y)).astype(float)
            S=center((ll[ids[1]]-ll[ids[2]])/(2*half))
            older=np.load(source/'scores.npz')['logits']
            chk['prior_l']=float(abs(ll[:4]-older[[0,1,10,25]]).max())
            T=targets(s.tag,S)
            save('train',Y=T,logits=ll,half=half);seal('train')
            del x,y
        else:
            chk['true']=float(abs(last_score(y[2])-last_score(y[labels.index('true')])).max())
            for n,a in tools.items():chk[n]=float(abs(last_score(a[0])-last_score(mid[0])).max())
            probes=t.stack([mid,*tools.values(),mid[:1]+delta,*windows])
            save('slope',levels=t.stack(levels),modes=last_score(probes),half=half)
            write(s.out/'audit.json',chk);write(s.out/'arms.json',labels)
            del x,windows,tools,probes
            t.cuda.empty_cache();full(y)
        assert max(chk.values())<.01,chk
def go(tag):
    check_write(R,6<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4739);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4739,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
