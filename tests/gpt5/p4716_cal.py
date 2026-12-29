from p4712_run import *
from p4713_run import ordinary
from p4716_panel import *
def start16(tag,kind,run):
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
        t.manual_seed(4716);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4716,seal=sha(seal),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
    rows=doc['rows']
    ids=[r['ids']for r in rows]
    x,idx=runner.inputs(ids)
    depth=describe(tag)['blocks']
    for j in range(depth):
        if j%5==0:check_write(R,3<<30)
        with s.layers(j)as(b,):ordinary(b,x)
        s.log('baseline B'+str(j),int(96*(j+1)/depth))
    score=array(s.score(x,idx))
    names=s.net.model.norm(x[ar(len(rows)),idx])
    take,order=np.unique(np.array([doc['objects'][r['g']] for r in rows]),return_inverse=True)
    logits=names@s.load('lm_head.weight',take.tolist()).T
    prop=array(logits.gather(1,gpu(order.reshape(-1,2))))
    assert all(np.isfinite(z).all()for z in [score,prop])
    check(err,'determinism',score[:16]-array(last_score(x[ar(16),idx[:16]])))
    np.savez(s.out/'natural.npz',color=score,name=prop)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start16(sys.argv[1],'cal',calibration)
