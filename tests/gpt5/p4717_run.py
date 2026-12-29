from p4712_run import *
from p4713_run import ordinary
from p4717_panel import *
def start17(tag,kind,run):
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
        t.manual_seed(4717);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4717,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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

from p4717_predict import *
from p4715_cross import execute,nrm
from p4686_retry import check
arms=['full','half','reverse','wrong','noise','V','QK','anchor']
def edits(x,n,route,err):
    pair=x[:2*n]
    m=(pair[::2]+pair[1::2])*.5
    z=x[2*n:];u=((z[::2]-z[1::2])*.5).reshape(3,4,*x.shape[1:])
    c=u.mean(1,keepdim=True);r=u-c
    def length(a):
        return t.linalg.vector_norm(a.flatten(2),dim=-1)
    def match(a):
        z=length(r)/length(a).clamp_min(1.e-12)
        b=a*z.view(3,4,*([1]*(x.ndim-1)))
        check(err,'norm',(length(b)-length(r))/(1+length(r)))
        return b
    wrong=match(r.roll(1,1))
    noise=match(r.index_select(-1,t.randperm(x.shape[-1],device=x.device)))
    check(err,'closure',(r+c-u)/(1+u.abs()))
    delta=t.cat([c[:,0]]+[v.flatten(0,1)for v in [u,c+.5*r,c-r,c+wrong,c+noise,c+r*(route==1),c+r*(route!=1),c[:1]+r]],0)
    # 0 midpoint, 1:3 natural (-,+), then pairs (-,+) for each operation
    a=t.empty(3+len(delta)*2,*m.shape,device=m.device,dtype=m.dtype)
    a[0]=m;a[1]=pair[1::2];a[2]=pair[::2]
    t.add(m,delta[:,None],alpha=-.25,out=a[3::2])
    t.add(m,delta[:,None],alpha=.25,out=a[4::2])
    check(err,'constant',(a[10]-m-.25*u[0,0])/(1+m.abs()))
    return a.flatten(0,1),array(u.flatten(2)),array(t.stack([length(r),length(wrong),length(noise)],-1))
def go(x,frame,err,pos):
    n=160;L=3+2*(3+len(arms)*12)
    last=x[:2*n,-1:];m=.5*(last[::2]+last[1::2])
    z=m.repeat(L,1,1);z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=(2*ar(n)).repeat(L)
    dyn=gpu([False]*L).repeat_interleave(n)
    fields=[];lens=[];traj=[]
    depth=describe(s.tag)['blocks']
    for k in range(14,depth):
        if k%4==0:check_write(R,4<<30)
        with s.layers(k)as(b,):
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:]))if k<=25 else None
            kv=natural(b,x)[0]
            buf=[]
            for v in kv:check(err,'samePrefix',v[:344:2,:,:-2]-v[1:344:2,:,:-2])
            if k<=25:
                parts=[];norms=[]
                for j,src in enumerate([kv[0][:,:,-2:-1],kv[1][:,:,-2:-1],q]):
                    a,part,ls=edits(src[:344],n,j,err)
                    if j==2:query=a
                    else:buf.append(a)
                    parts.append(part);norms.append(ls)
                    del a
                fields.append(np.concatenate(parts,-1));lens.append(np.stack(norms))
            else:
                query=None
                for v in kv:
                    v=v[:2*n,:,-2:-1]
                    u=(.5*(v[::2]+v[1::2])).repeat(L,1,1,1)
                    u[n:2*n]=v[1::2];u[2*n:3*n]=v[::2]
                    buf.append(u)
            execute(b,kv,z,origin,buf,query,dyn)
            states=z.view(L,n,-1)
            for j in (0,1):
                ref=x[1-j:2*n:2,-1]
                check(err,'nativeHS',(states[1+j]-ref)/(1+ref.abs()))
            traj.append(array(t.linalg.vector_norm(states-states[:1],dim=-1)))
            del kv,buf,query
        s.log('frame '+str(frame)+' B'+str(k),20+frame*39+int((k-13)/(depth-14)*39))
    y=array(last_score(z[:,0])).reshape(L,N,2,11)
    raw=array(last_score(x[:2*n,-1])).reshape(N,2,2,11)
    check(err,'native',raw-y[2:0:-1].transpose(1,2,0,3))
    data=dict(mid=y[0],natural=raw,replay=y[1:3],offsets=np.stack(fields),norms=np.stack(lens),depth=np.stack(traj),
         common=y[3:9].reshape(3,2,N,2,11).transpose(2,3,0,1,4))
    grid=y[9:].reshape(len(arms),3,4,2,N,2,11)
    for j,key in enumerate(arms):data[key]=grid[j].transpose(3,4,0,1,2,5)
    check(err,'oldOffset' if not frame else 'recentOffset',data['offsets'][:,frame]-np.load(p16/'cross'/s.tag[0]/('test0.npz' if frame else 'train.npz'))['offsets'])
    check(err,'anchor0',data['full'][:,:,0]-data['anchor'][:,:,0])
    if frame==0:data['single']=array(last_score(x[ar(320)+344,pos])).reshape(N,2,2,11)
    assert all(np.isfinite(v).all()for v in data.values())
    np.savez(s.out/f'frame{frame}.npz',**data)
@t.no_grad()
def study(doc,tag,err):
    x,pos=runner.inputs([r['ids']for r in doc['train']+doc['rows']+doc['aux']])
    assert len(x)==1344 and (pos[:1024]==s.W-1).all()
    F={}
    for k in range(14):
        if k in (0,8):F['embed' if k==0 else 'h8']=features(x)
        with s.layers(k)as(b,):ordinary(b,x)
        s.log('early B'+str(k),int(18*(k+1)/14))
    F['h14']=features(x)
    predict(s.out,tag,F)
    s.log('forecast sealed',20)
    for frame in range(2):
        batch=t.cat((x[336:680],x[1024:]))if frame==0 else x[680:1024].clone()
        go(batch,frame,err,pos[1024:])
    write(s.out/'arms.json',dict(arms=arms,order=['mid','natural(-,+)','common x3(-,+)','arms x3 x4(-,+)'],dose=.25,methods=methods))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start17(sys.argv[1],'cross',study)
