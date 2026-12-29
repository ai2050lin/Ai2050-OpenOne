from p4712_run import *
from p4713_run import ordinary
from p4719_panel import *
def start19(tag,kind,run):
    check_write(R,5<<30)
    seal=R/'seal.json';old.verify(seal)
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/kind/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(parents=True)
        t.manual_seed(4719);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4719,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            s.init_scores()
            checkers={}
            run(doc,tag,checkers)
            write(s.out/'audit.json',checkers)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')

            raise

from p4719_predict import *
from p4715_cross import execute,nrm
from p4686_retry import check
paths=['K','V','Q']
curves=['K','V','Q','reverse','noise','small']
L=5+3*len(curves)*8
def profiles(a,tag):
    w=describe(tag);kv=w['width']//w['heads']*w['kv_heads']
    x=a['offsets'].astype(float)
    c=x.mean(1,keepdims=True)
    r=np.split(x-c,[kv,2*kv],-1)
    unit=np.linalg.norm(a['units'])
    amp=np.stack([np.linalg.norm(h,axis=-1)for h in r])
    amp*=unit/np.linalg.norm(amp,axis=1,keepdims=True)
    rng=np.random.default_rng(4719);out=[]
    for i,u in enumerate(r):
        h=u/np.linalg.norm(u,axis=-1,keepdims=True)
        noise=h[:,:,rng.permutation(h.shape[-1])]
        out.append(np.stack([*(h*v[...,None] for v in amp),h*amp[i,::-1,:,None],noise*amp[i,:,:,None],.5*h*amp[i,:,:,None]]))
    return np.split(c,[kv,2*kv],-1),out,amp,unit
def arm(src,j,k,c,h,extras,err):
    n=480
    pair=src[:960];m=(pair[::2]+pair[1::2])*.5
    out=t.empty((L*n+320*extras.shape[0],*m.shape[1:]),device=m.device,dtype=m.dtype)
    a=out[:L*n].view(L,*m.shape);a[0]=m;a[1]=pair[1::2];a[2]=pair[::2]
    if k>=26:
        a[3:]=m;out[L*n:].view(-1,160,*m.shape[1:])[:]=m[:160]
        return out
    k-=14  # B14 is index 0 in the frozen twelve-block window
    center=gpu(c[j][k].astype(np.float32)).reshape(1,*m.shape[1:])
    d=center.repeat(1+12*len(curves),*([1]*(m.ndim-1)))
    lo=1+4*j*len(curves);hi=lo+4*len(curves)
    d[lo:hi]+=gpu(h[j][:,k].astype(np.float32)).reshape_as(d[lo:hi])
    t.add(m,d[:,None],alpha=-.25,out=a[3::2]);t.add(m,d[:,None],alpha=.25,out=a[4::2])
    v=center+extras if j==1 else center.expand(len(extras),*center.shape[1:])
    b=out[L*n:].view(-1,160,*m.shape[1:])
    t.add(m[:160],v[:,None],alpha=-.25,out=b[::2])
    t.add(m[:160],v[:,None],alpha=.25,out=b[1::2])
    check(err,'base',(a[3]+a[4]-2*m)/(1+m.abs()))
    return out
def layer(z):
    a=z[:L*480].view(L,3,160,-1)
    base=a[4]-a[3]
    ans=[]
    for j in range(3):
        fields=[]
        for i in range(4):
            p=5+8*(j*len(curves)+i)
            h=2*(a[p+1:p+8:2]-a[p:p+8:2]-base)
            fields.append(array(t.stack([(h[:,l]*h[:,r]).sum(-1) for l,r in [(0,0),(1,1),(2,2),(0,1),(1,2),(0,2)]])))
        ans.append(np.stack(fields))
    return np.stack(ans)
@t.no_grad()
def study(doc,tag,err):
    prior=p18/'cross'/tag[0]/'test.npz'
    with np.load(prior)as a:c,h,amp,total=profiles(a,tag)
    d=len(doc['donors'])//2
    oldrows=read(p17/f'{tag}.json')['rows'][320:344]
    x,pos=runner.inputs([r['ids']for r in doc['rows']])
    assert len(x)==960 and (pos==s.W-1).all()
    main=s.W,s.rot
    y,stop=runner.inputs([r['ids']for r in doc['donors']+oldrows+doc['aux']])
    alt=s.W,s.rot
    F={}
    for k in range(14):
        if k in (0,8):F['embed'if k==0 else 'h8']=mapping(y,stop,doc)
        with s.layers(k)as(b,):
            s.W,s.rot=main;ordinary(b,x)
            s.W,s.rot=alt;ordinary(b,y)
        s.log('early B'+str(k),int(19*(k+1)/14))
    F['h14']=mapping(y,stop,doc)
    predict(s.out,tag,F);s.log('forecast sealed',20)
    n=480
    last=x[:,-1:];m=.5*(last[::2]+last[1::2])
    z=t.cat([m.repeat(L,1,1),m[:160].repeat(2*d,1,1)])
    z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=t.cat([(2*ar(n)).repeat(L),(2*ar(160)).repeat(2*d)])
    dyn=gpu([False]).expand(len(z))
    depth=describe(tag)['blocks'];traj=[];raw=[]
    for k in range(14,depth):
        if k%3==0:check_write(R,4<<30)
        with s.layers(k)as(b,):
            s.W,s.rot=alt
            if k<=25:
                vv=natural(b,y)[0][1]
                v=vv[ar(2*d),:,stop[:2*d]-1,:].unsqueeze(2)
                u=(v[::2]-v[1::2])*.5
                r=u.view(2,d//2,-1)
                extra=(r-r.mean(1,keepdim=True)).view_as(u)
                raw.append(array(u.flatten(1)));del vv,v,u,r
            else:ordinary(b,y)
            s.W,s.rot=main
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:]))if k<=25 else None
            kv=natural(b,x)[0]
            buf=[]
            for j,v in enumerate(kv):
                check(err,'prefix',v[::2,:,:-2]-v[1::2,:,:-2])
                buf.append(arm(v[:,:,-2:-1],j,k,c,h,extra,err))
            query=arm(q,2,k,c,h,extra,err)if k<=25 else None
            execute(b,kv,z,origin,buf,query,dyn)
            for j in (0,1):
                ref=x[1-j::2,-1]
                check(err,'nativeHS',(z[n*(j+1):n*(j+2),0]-ref)/(1+ref.abs()))
            traj.append(layer(z))
            del query,buf,kv
        s.log('cross B'+str(k),20+int((k-13)*79/(depth-14)))
    ys=np.concatenate([array(last_score(a[:,0]))for a in z.split(256)])
    grid=ys[:L*n].reshape(L,3,N,2,11)
    plant=ys[L*n:].reshape(2,d//2,2,N,2,11).transpose(3,4,0,1,2,5)
    base=grid[3:5].transpose(1,2,3,0,4)
    natural0=array(last_score(x[:,-1])).reshape(3,N,2,2,11)
    check(err,'replay',natural0-grid[2:0:-1].transpose(1,2,3,0,4))
    with np.load(prior)as a:
        check(err,'oldCommon',base-a['common'])
        check(err,'oldNatural',natural0-a['natural'])
    data=dict(natural=natural0,replay=grid[1:3],common=base,mid=grid[0],amp=amp,total=total,
        grid=grid[5:].reshape(3,len(curves),4,2,3,N,2,11).transpose(0,1,4,5,6,2,3,7),
        donorV=np.stack(raw),depth=np.stack(traj),plant=plant,
        donorScores=array(last_score(y[ar(len(y)),stop])))
    assert all(np.isfinite(v).all()for v in data.values())
    np.savez(s.out/'test.npz',**data)
    write(s.out/'arms.json',dict(paths=paths,curves=curves,L=L,depthGram=['00','11','22','01','12','02']))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start19(sys.argv[1],'cross',study)
