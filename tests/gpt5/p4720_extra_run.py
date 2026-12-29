from p4712_run import *
from p4713_run import ordinary
from p4715_cross import execute
from p4715_predict import kernels,fit,lock
from p4719_run import profiles
from p4717_predict import response
from p4686_retry import check
from p4720_extra import *
from p4720_run import calc,perturb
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
        t.manual_seed(4720);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4720,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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


@t.no_grad()
def study(doc,tag,err):
    c,h,total=calc(tag)
    x,pos=runner.inputs([r['ids']for r in doc['rows']])
    n=24;assert len(x)==2*n and (pos==s.W-1).all()
    main=s.W,s.rot
    d=len(doc['donors'])//2
    y,stop=runner.inputs([r['ids']for r in doc['donors']+doc['aux']])
    alt=s.W,s.rot;raw=[]
    for k in range(14):
        with s.layers(k)as(b,):
            s.W,s.rot=main;ordinary(b,x)
            s.W,s.rot=alt;ordinary(b,y)
        s.log('early B'+str(k),int(28*(k+1)/14))
    last=x[:,-1:];mid=(last[::2]+last[1::2])*.5
    idx=ar(n);L=5
    z=mid.repeat(L+2*d,1,1)
    z[n:2*n]=last[1::2];z[2*n:3*n]=last[::2]
    origin=(2*idx).repeat(L+2*d)
    dyn=gpu([False]).expand(len(z))
    depth=describe(tag)['blocks']
    for k in range(14,depth):
        if k%3==0:check_write(R,3<<30)
        with s.layers(k)as(b,):
            s.W,s.rot=alt
            delta=extra=cc=None
            if k<26:
                vv=natural(b,y)[0][1]
                v=vv[ar(2*d),:,stop[:2*d]-1,:].flatten(1)
                r=(.5*(v[::2]-v[1::2])).reshape(2,d//2,-1)
                raw.append(array(r));del vv,v
                extra=(r-r.mean(1,keepdim=True)).reshape(d,-1)
                delta=np.empty((0,h.shape[-1]))
                cc=[a[k-14]for a in c]
            else:ordinary(b,y)
            s.W,s.rot=main
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:])) if k<26 else None
            kv=natural(b,x)[0]
            perturb(b,kv,x,z,origin,q,dyn,L,cc,delta,extra,idx,err)
            for j in (0,1):
                ref=x[1-j::2,-1]
                check(err,'nativeHS',(z[n*(1+j):n*(2+j),0]-ref)/(1+ref.abs()))
            del q,kv
        s.log('response B'+str(k),30+int((k-13)*68/(depth-14)))
    scores=np.concatenate([array(last_score(a[:,0]))for a in z.split(256)])
    grid=scores[:L*n].reshape(L,12,2,11)
    common=grid[3:5].transpose(1,2,0,3)
    natural0=array(last_score(x[:,-1])).reshape(12,2,2,11)
    check(err,'replay',natural0-grid[2:0:-1].transpose(1,2,0,3))
    with np.load(primary/'basis'/tag[0]/'test.npz')as a:
        check(err,'oldCommon',common-a['common'][80:92]);check(err,'oldNatural',natural0-a['natural'][80:92])
    data=dict(natural=natural0,replay=grid[1:3],common=common,
        plant=scores[L*n:].reshape(2,d//2,2,12,2,11).transpose(3,4,0,1,2,5),
        raw=np.stack(raw),behavior=np.concatenate([array(last_score(a))for a in y[ar(len(y)),stop].split(256)]))
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez(s.out/'test.npz',**data)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start19(sys.argv[1],'test',study)
