from p4712_run import *
from p4713_run import ordinary
from p4715_panel import *
def start15(tag,kind,run):
    check_write(R,5<<30)
    seal=R/(kind+'_seal.json');old.verify(seal)
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/kind/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(parents=True)
        t.manual_seed(4715);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4715,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
def calibration(doc,tag,err):
    rows=doc['ctrl']+doc['single']+doc['main']
    ids=[r['ids']for r in rows]
    x,idx=runner.inputs(ids)
    depth=describe(tag)['blocks']
    for j in range(depth):
        if j%5==0:check_write(R,3<<30)
        with s.layers(j)as(b,):ordinary(b,x)
        s.log('baseline B'+str(j),int(96*(j+1)/depth))
    score=array(s.score(x,idx))
    n=len(doc['ctrl']);e=n+len(doc['single'])
    ix=ar(n//2)*2+1
    names=s.net.model.norm(x[ix,idx[ix]])
    take,order=np.unique(np.repeat(doc['objects'][:2*N],16,0),return_inverse=True)
    logits=names@s.load('lm_head.weight',take.tolist()).T
    prop=array(logits.gather(1,gpu(order.reshape(-1,2))))
    a=dict(controls=score[:n:2].reshape(2*N,8,2,11),name=prop.reshape(2*N,8,2,2),
           single=score[n:e].reshape(2*N,2,2,11),label=score[e:].reshape(-1,8,11))
    assert all(np.isfinite(z).all()for z in a.values())
    check(err,'determinism',score[e:e+16]-array(last_score(x[ar(16)+e,idx[e:e+16]])))
    np.savez(s.out/'natural.npz',**a)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start15(sys.argv[1],'cal',calibration)
