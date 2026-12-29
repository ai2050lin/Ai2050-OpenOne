from p4712_run import *
from p4713_run import ordinary
from p4718_panel import *
def start18(tag,kind,run):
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
        t.manual_seed(4718);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4718,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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

from p4718_predict import *
from p4715_cross import execute,nrm
from p4686_retry import check
arms=['K','V','KV','Q','QK','QV','QKV','wrong','noise','half','nativeV','nativeQK','nativeFull']
L=5+8*len(arms)
def operate(src,route,unit,err):
    n=480
    pair=src[:960];m=(pair[::2]+pair[1::2])*.5
    u=(src[960::2]-src[961::2])*.5;c=u.mean(0,keepdim=True)
    r=u-c
    def normalize(a):
        h=t.linalg.vector_norm(a.flatten(1),dim=1)
        v=a*(unit/h.clamp_min(1.e-12)).view(4,*([1]*(a.ndim-1)))
        check(err,'norm',(t.linalg.vector_norm(v.flatten(1),dim=1)-unit)/(1+unit))
        return v
    e=normalize(r);noise=normalize(r.index_select(-1,t.randperm(r.shape[-1],device=r.device)))
    vec=[c]+[c+e*int(mask&(1<<route)!=0)for mask in range(1,8)]
    vec.extend([c+e.roll(1,0),c+noise,c+.5*e,c+r*(route==1),c+r*(route!=1),u])
    d=t.cat(vec)
    a=t.empty(L,n,*m.shape[1:],device=m.device,dtype=m.dtype)
    a[0]=m;a[1]=pair[1::2];a[2]=pair[::2]
    t.add(m,d[:,None],alpha=-.25,out=a[3::2]);t.add(m,d[:,None],alpha=.25,out=a[4::2])
    return a.flatten(0,1),array(u.flatten(1)),array(e.flatten(1))
def layer_map(z):
    # finite signed secant of the last state, subtract common response
    a=z.view(L,3,160,-1)
    b=(a[4]-a[3])*2
    out=[]
    for k in [0,1,3,4,6]:
        i=5+8*k
        h=((a[i+1:i+8:2]-a[i:i+8:2])*2-b).permute(1,2,0,3)
        out.append(array(t.stack([(h[l]*h[r]).sum(-1)for l,r in [(0,0),(1,1),(2,2),(0,1),(1,2),(0,2)]])))
    return np.stack(out)
@t.no_grad()
def study(doc,tag,err):
    x,pos=runner.inputs([r['ids']for r in doc['train']+doc['rows']+doc['aux']])
    assert len(x)==1632 and (pos[:1312]==s.W-1).all()
    F={}
    for k in range(14):
        if k in (0,8):F['embed' if k==0 else 'h8']=extract(x)
        with s.layers(k)as(b,):ordinary(b,x)
        s.log('early B'+str(k),int(18*(k+1)/14))
    F['h14']=extract(x)
    predict(s.out,tag,F)
    s.log('forecast sealed',20)
    # all three receivers share the operations extracted from the label-frame donors
    x=t.cat([x[344:664],x[672:1312],x[664:672],x[1312:]])
    n=480
    last=x[:960,-1:];m=.5*(last[::2]+last[1::2])
    z=m.repeat(L,1,1);z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=(2*ar(n)).repeat(L)
    dyn=gpu([False]*L).repeat_interleave(n)
    depth=describe(tag)['blocks']
    offsets=[];eq=[];units=[];traj=[]
    for k in range(14,depth):
        if k%3==0:check_write(R,4<<30)
        with s.layers(k)as(b,):
            q=b.self_attn.q_proj(b.input_layernorm(x[:968,-1:]))if k<=25 else None
            kv=natural(b,x)[0]
            buf=[]
            for v in kv:check(err,'prefix',v[:968:2,:,:-2]-v[1:968:2,:,:-2])
            if k<=25:
                src=[kv[0][:968,:,-2:-1],kv[1][:968,:,-2:-1],q]
                sizes=[]
                for y in src:
                    u=(y[960::2]-y[961::2])*.5
                    sizes.append((u-u.mean(0)).square().sum().sqrt()/2)
                unit=t.stack(sizes).min()
                assert unit.item()>0
                units.append(unit.item());raw=[];equal=[]
                for idx,y in enumerate(src):
                    a,r,e=operate(y,idx,unit,err)
                    if idx==2:query=a
                    else:buf.append(a)
                    raw.append(r);equal.append(e)
                    del a
                offsets.append(np.concatenate(raw,-1));eq.append(np.concatenate(equal,-1))
            else:
                query=None
                for v in kv:
                    v=v[:960,:,-2:-1];u=(.5*(v[::2]+v[1::2])).repeat(L,1,1,1)
                    u[n:2*n]=v[1::2];u[2*n:3*n]=v[::2]
                    buf.append(u)
            execute(b,kv,z,origin,buf,query,dyn)
            states=z.view(L,n,-1)
            for j in (0,1):
                ref=x[1-j:960:2,-1]
                check(err,'nativeHS',(states[1+j]-ref)/(1+ref.abs()))
            traj.append(layer_map(z))
            del kv,buf,query
        s.log('B'+str(k),20+int((k-13)*79/(depth-14)))
    y=np.concatenate([array(last_score(h[:,0]))for h in z.split(256)]).reshape(L,3,N,2,11)
    raw=array(last_score(x[:960,-1])).reshape(3,N,2,2,11)
    check(err,'native',raw-y[2:0:-1].transpose(1,2,3,0,4))
    data=dict(mid=y[0],natural=raw,replay=y[1:3],offsets=np.stack(offsets),equal=np.stack(eq),units=np.array(units),depth=np.stack(traj),
        common=y[3:5].transpose(1,2,3,0,4),single=array(last_score(x[ar(320)+968,pos[1312:]])).reshape(N,2,2,11))
    grid=y[5:].reshape(len(arms),4,2,3,N,2,11)
    for j,key in enumerate(arms):data[key]=grid[j].transpose(2,3,4,0,1,5)
    assert all(np.isfinite(v).all()for v in data.values())
    np.savez(s.out/'test.npz',**data)
    write(s.out/'arms.json',dict(arms=arms,dose=.25,L=L,depthRoutes=['K','V','Q','QK','QKV'],gram=['00','11','22','01','12','02']))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start18(sys.argv[1],'cross',study)
