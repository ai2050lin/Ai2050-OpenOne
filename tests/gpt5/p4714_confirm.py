from p4714_run import *
from p4714_disjoint import L,get,prepare

def main(tag):
    check_write(L,5<<30)
    old.verify(L/'seal.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=L/tag[0]
    doc=read(L/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4714);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4714,seal=sha(L/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
def run(doc,tag,err):
    source=R/tag[0]
    for k,h in read(source/'done.json').items():assert sha(source/k)==h
    assert read(source/'plan.json')['seal']==sha(R/'seal.json')
    inputs=doc['main']
    trainDoc=read(R/f'{tag}.json')
    assert inputs[:8*NF]==[x for x in trainDoc['main'][:NF*24] if not x['hint']]
    x,p=runner.inputs([a['ids']for a in inputs])
    assert (p==s.W-1).all()
    maps={}
    ix=ar(NT*8)
    for k in range(14):
        if k in (0,8):maps[str(k)]=maps14(x)
        if k==8:early=x[NF*8:,-10:].clone()
        with s.layers(k) as (b,):
            kv=natural(b,x)[0]
            if k>=8:suffix(b,kv,early,(ix^1)+8*NF)
            del kv
        s.log('early B'+str(k),int(39*(k+1)/14))
    maps['14']=maps14(x)
    import shutil
    shutil.copyfile(source/'train.npz',s.out/'train.npz')
    seal14(maps,dict(np.load(source/'train.npz')),s.out)
    with np.load(source/'forecast.npz')as prev, np.load(s.out/'forecast.npz')as now:
        for name in ('G0','G8','G14'):
            check(err,'kernel',prev[name][...,:NF]-now[name][...,:NF])
        check(err,'mean',prev['avg']-now['avg'])
    s.log('forecasts sealed',47)
    test=late(x[8*NF:],early,err,27)
    np.savez(s.out/'test.npz',**test)
    del x,early,maps
    ctrl=doc['name']+doc['single']
    x,p=runner.inputs([r['ids']for r in ctrl])
    depth=describe(tag)['blocks']
    for k in range(depth):
        with s.layers(k)as(b,):ordinary(b,x)
        if k%3==0:s.log('controls B'+str(k),74+int(25*(k+1)/depth))
    stop=len(doc['name'])
    order=np.repeat(doc['first'],8,axis=0)
    names=s.net.model.norm(x[ar(stop),p[:stop]])
    take,gather=np.unique(order,return_inverse=True)
    scores=names@s.load('lm_head.weight',take.tolist()).T
    ans=dict(name=array(scores.gather(1,gpu(gather.reshape(-1,2)))),single=array(s.score(x[stop:],p[stop:])))
    assert all(np.isfinite(v).all()for v in ans.values())
    np.savez(s.out/'control.npz',**ans)

if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    elif sys.argv[1]=='seal':
        old.verify(R/'seal.json');assert not (L/'seal.json').exists()
        gs=prepare();assert gs==read(L/'groups.json')
        for tag in MODELS:assert read(L/f'{tag}.json')==get(tag,gs)
        files=[L/'protocol.md',R/'seal.json',*L.glob('*.json'),Path(__file__).resolve(),ROOT/'tests/gpt5/p4714_disjoint.py']
        write(L/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in files})
        print(time.strftime('%F %T'),'ready')
    else:main(sys.argv[1])
