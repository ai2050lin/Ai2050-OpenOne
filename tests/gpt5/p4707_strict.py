"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4707_math import *
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'seal.json');old.verify(R/'null_code.json');old.verify(R/'null_lock.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/('strict_'+tag[0])
    assert (R/'l/done.json').exists() and (R/tag[0]/'done.json').exists()
    for f,d in read(R/tag[0]/'done.json').items():assert sha(R/tag[0]/f)==d
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4707);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4707,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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

from p4703_run import step
from p4707_run import unit,mag

def project(x,layer,tag,mode,errors,key):
    sensor=np.load(R/tag[0]/f'{mode}{layer}.npz')
    def load(v):return t.as_tensor(sensor[v],device=x.device)
    mu,w,basis,cent=map(load,['mu','w','basis','cent'])
    size=6**.5
    def field(x):return unit(x.double()).flatten(1)/size
    u=field(x)
    nclass=len(cent)
    choose=(ar(len(x))//nclass)%nclass
    out={}
    measure={}
    def score(a):return (unit(a).double().flatten(1)/size-mu)@w
    base=score(x)
    measure['base']=array(base.float())
    for name,goal in [('zero',0*cent[choose]),('tiny',.001*cent[choose])]:
        z=u
        for _ in range(10):
            z=z-((z-mu)@basis-goal)@basis.T
            z=unit(z.view_as(x)).flatten(1)/size
        v=(z.view_as(x)*size*mag(x.double())).float()
        check(errors,key+'Length',(mag(v)-mag(x))/mag(x))
        q=score(v)
        ratio=q.norm()/base.norm()
        check(errors,key+name,ratio,1.e-5 if name=='zero'else .005)
        if name=='tiny':
            assert (q.argmax(1)==choose).all()
        out[name]=v
        measure[name]=array(q.float())
    delta=out['zero']-x
    control=delta[:,:,t.randperm(x.shape[-1],device=x.device)]
    out['shuffle']=x+control
    check(errors,key+'equal',(mag(control)-mag(delta))/(1+mag(delta)))
    measure['size']=array(mag(delta))
    np.savez(s.out/f'{key}.npz',**measure)
    return out
@t.no_grad()
def run(doc,tag,errors):
    ix=[256+i for i,r in enumerate(doc['three'])if r['mode']=='near']
    ids=np.r_[np.arange(256),ix]
    rows=doc['binary']+[r for r in doc['three']if r['mode']=='near']
    n=len(rows);assert n==544
    x,p=runner.inputs([r['ids']for r in rows])
    ii=ar(n)
    l=(s.W-10+ar(10))[None].expand(n,-1)
    pos=(l,l);full=(l,ar(s.W)[None,None,None,:]<=l[:,None,:,None],tuple(v[0,l]for v in s.rot))
    paths={};depth=len(s.net.model.layers)
    for k in range(depth):
        if k%8==0:check_write(R,3<<30)
        if k in (8,14):
            h=x[:,-10:-4]
            b=project(h[:256],k,tag,'binary',errors,'binary'+str(k))
            c=project(h[256:],k,tag,'three',errors,'three'+str(k))
            for arm in b:paths[str(k)+arm]=t.cat((t.cat((b[arm],c[arm])),x[:,-4:]),1)
            del b,c,h
        with s.layers(k)as(block,):
            mem=[]
            for lo in range(0,n,64):
                part=x[lo:lo+64]
                cache=Cache()
                new=block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                if k>=8:mem.append(cache.full)
                part.copy_(new)
            if k>=8:
                kv=tuple(t.cat(q)for q in zip(*mem))
                for name,h in paths.items():step(block,kv,ii,h,full,pos,'none')
                del kv
        if k%2==1:s.log('strict B'+str(k),int(99*(k+1)/depth))
    data={name:array(last_score(h[:,-1]))for name,h in paths.items()}
    data['base']=array(s.score(x,p))
    prev=np.load(R/tag[0]/'endpoints.npz')
    check(errors,'natural',data['base']-prev['base'][ids])
    assert all(np.isfinite(x).all()for x in data.values())
    np.savez(s.out/'strict.npz',ids=ids,**data)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
