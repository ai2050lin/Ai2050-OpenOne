"""P4740. Two passes, strictly separate name pools, frozen early predictions."""
from p4738_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal,products
from p4740_panel import *
def fit(tag,fs):
    T=np.load(old39/tag/'train.npz')['Y']
    train=np.load(old38/tag/'early.npz')
    out={'mean':T.mean(0),'cap':np.quantile(abs(T[:,2]),.95)}
    for k,x in fs.items():
        a=train['hs'+str(k)].astype(float)
        out['p'+str(k)]=np.concatenate([krr(a,T,q.astype(float))for q in np.array_split(x,4,axis=1)])
    return out
def calibrate(e,dev,frame):
    q={}
    for k in ('0','8','14'):
        err=(dev['truth']-dev['p'+k]).reshape(32,16,-1)
        for n in [4,8,16,32]:
            q[k+'n'+str(n)]=e['p'+k]+err[:n].mean(0)[frame]
        q[k+'global']=e['p'+k]+err[:16].mean((0,1))
        q[k+'wrong']=e['p'+k]+err[:16].mean(0)[frame^1]
    q['mean16']=dev['truth'].reshape(32,16,-1)[:16].mean(0)[frame]
    return q
def contrast(x,frame,dev,k):
    other=ar(len(x))^1
    if dev is None:
        val=x.view(32,16,-1)[:16].mean(0)
        return val[ar(16)^1]-val
    m=dev[k][gpu(frame)]
    dx=x[other]-x
    return t.stack([m.square().sum(-1),dx.square().sum(-1),(m*dx).sum(-1)],1)
def score_target(gu,z,ll,h):
    y=center(ll.astype(float))
    return np.c_[gu[2]-gu[1],z[2]-z[1],(y[4]-y[5])/(2*h),y[3],y[2]-y[3],np.zeros((len(y[0]),2))]
@t.no_grad()
def run(doc):
    end=doc['model']['blocks'];at=end-6;heads=doc['model']['heads']
    prior=np.load(old39/s.tag/'map.npz');idx=gpu(prior['idx']);j=int(prior['j']);chosen=prior['chosen']
    half=float(prior['half']);d=readrows(at,doc['units']);chk={};dev=None
    for stage in ['cal','rows']:
        test=stage=='rows';rows=doc[stage];frame=np.array([r['frame']for r in rows])
        x,p=runner.inputs([r['ids']for r in rows]);ii=ar(len(p));fs={};track={}
        assert not (p!=p[ii^1]).any()
        span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
        for k in range(at+1):
            if k in (0,8,14):fs[k]=cpu(features(x,p,rows))
            if k==14:
                e=fit(s.tag,fs)
                if test:e.update(calibrate(e,dev,frame))
                save(stage+'_early',**e,**{'hs'+str(l):v for l,v in fs.items()});seal(stage+'_early')
                fs.clear()
                s.log(stage+' predictions sealed',int(test)*22+int([15,56][test]*(k+1)/(at+1)))
                h=x[ii,p][None].expand(2,-1,-1).clone()
            track['hs'+str(k)]=contrast(x[ii,p],frame,dev,'hs'+str(k))
            with s.layers(k)as(b,):
                _,_,mem=capture(b,x,p,k,d,heads)
                if k>=14:
                    prev=h
                    h,ao,z=masked(b,mem,p,prev,span,int(chosen[k,0]),heads,idx)
                    del mem
                    if k==at-2:h=t.cat([h,h[:1]])
                    if k==at:
                        gu=products(prev,ao,d,j);zz=z[:,:,j]
                        col=b.mlp.down_proj.weight[:,idx[j]]
                        chk[stage+'native']=float(abs(h[0]-x[ii,p]).max())
                        chk[stage+'product']=float(abs(gu.prod(-1)-zz).max())
                        D=h[2]+(zz[1]-zz[2])[:,None]*col
                        track['D']=contrast(D,frame,dev,'D')
                        arms=dict(nat=h[0],NR=h[1],J=h[2],D=D,plus=D+half*col,minus=D-half*col)
                        if test:
                            shift=dev['D'][gpu(frame)]
                            noise=t.randn_like(D)
                            noise=F.normalize(noise-(noise*shift).sum(1,keepdim=True)/shift.square().sum(1,keepdim=True)*shift,dim=1)*shift.norm(dim=1,keepdim=True)
                            chk['equal']=float(abs(noise.norm(dim=1)-shift.norm(dim=1)).max())
                            chk['perp']=float(abs((F.normalize(noise,dim=1)*F.normalize(shift,dim=1)).sum(1)).max())
                            for name,v in [('shared',shift),('back',-shift),('rand',noise)]:
                                arms[name]=D+v;arms[name+'P']=D+v+half*col;arms[name+'M']=D+v-half*col
                            arms['other']=D[ii^1]
                            arms['largeP']=D+2*half*col;arms['largeM']=D-2*half*col
                            for name,key in [('zero','p14'),('few','14n16'),('global','14global')]:
                                dose=np.clip(e[key][:,2],-e['cap'],e['cap'])
                                arms[name]=D+gpu(dose).float()[:,None]*col
                        arms['true']=D+(zz[2]-zz[1])[:,None]*col
                        labels=list(arms);y=t.stack(list(arms.values()))
                        save(stage+'_map',gu=gu,z=zz,pos=p,chosen=chosen,idx=idx,j=j,half=half,col=col)
                        write(s.out/(stage+'_arms.json'),labels)
                        del arms,prev,h
            s.log(stage+' B'+str(k),int(test)*22+int([15,56][test]*(k+1)/(at+1)))
        assert max(chk.values())<.01,chk
        trace=[last_score(y[3:6])]
        for k in range(at+1,end):
            with s.layers(k)as(b,):
                _,_,kv=natural(b,x,p,ii>=0,True)
                for chunk in y.split(5):step(b,kv,chunk,p)
                del kv
                track['hs'+str(k)]=contrast(x[ii,p],frame,dev,'hs'+str(k))
                trace.append(last_score(y[3:6]))
            s.log(stage+' late B'+str(k),[15,78][test]+[1,3][test]*(k-at))
        ll=last_score(y)
        chk[stage+'true']=float(abs(ll[2]-ll[-1]).max())
        chk[stage+'nat']=float(abs(ll[0]-last_score(x[ii,p])).max())
        if test:chk['other']=float(abs(ll[labels.index('other')]-ll[3,ii^1]).max())
        save(stage+'_track',**track,levels=t.stack(trace))
        if not test:dev=dict(**track,**e,truth=score_target(cpu(gu).astype(float),cpu(zz).astype(float),cpu(ll),half))
        del x,ao,z,trace
        assert max(chk.values())<.01,chk
        t.cuda.empty_cache()
        if test:full(y)
        else:
            save('calibration',truth=dev['truth']);seal('calibration')
            root=s.out;s.out=root/'reference';s.out.mkdir()
            full(y);s.out=root
            write(root/'reference.json',{'scores':sha(root/'reference/scores.npz')})
        del y
        s.log(stage+' scored',98 if test else 22)
    write(s.out/'audit.json',chk)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4740);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4740,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
