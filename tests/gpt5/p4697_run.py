"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4697_predict import *
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'seal.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4697);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4697,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            run(doc)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
@t.no_grad()
def run(doc):
    rows=doc['rows']
    rec,don=gpu(doc['edges']).T
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows])
    idx=ar(len(rows))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    lo,hi=[gpu([row[key]for row in rows])for key in ['lo','hi']]
    assert (hi+hi-lo<=slots[:,0]).all() and (hi[rec]==hi[don]).all() and (p[rec]==p[don]).all()
    span=(ar(s.W)[None,:]>=lo[:,None])&(ar(s.W)[None,:]<hi[:,None])
    rot=tuple(v[0,slots]for v in s.rot)
    errors={};depth=len(s.net.model.layers)
    assert depth==describe(s.tag)['blocks']
    windows={'early':(0,7),'mid':(7,14),'pre':(14,20),'dynamic':(14,depth),'A':(20,26),'B':(26,32)}
    for rem in (12,6,0):windows['end'+str(rem)]=(depth-rem-6,depth-rem)
    live={};probe={};strength=[];lens=[]
    replay=x[idx[:,None],slots].clone()
    s.log('start',1)
    for k in range(depth):
        h=x[idx[:,None],slots]
        if k in (0,4,8,14):
            pooled=t.bmm(span[:,None].float(),x)/span.sum(1)[:,None,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled,x[idx,hi-1][:,None],h],1)))
        if k==14:
            check_write(R,3<<30)
            fit(s.tag,s.out,doc)
            s.log('locked',24)
        for name,(a,b) in windows.items():
            if k==a:
                live[name]=h[rec]
                if name.startswith('end'):
                    for sign in ('plus','minus','wrong'):probe[(name,sign)]=h[rec]
        with s.layers(k)as (block,):
            mem=[]
            for st in range(0,len(x),32):
                part=x[st:st+32]
                cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                mem.append(cache.full)
            kv=tuple(t.cat(v)for v in zip(*mem))
            args=(block,kv,slots,mask,rot,rows)
            advance(*args,replay,idx)
            ref=x[idx[:,None],slots]
            check(errors,'replay',array((replay-ref)/(1+ref.abs())))
            for name,v in live.items():
                advance(*args,v,rec,don if k<windows[name][1] else None)
            if k>=depth-18:
                w,other,near,size=instrument(block,kv,h,mask,rot,rows,rec,don)
                magnitude=norm(w)
                assert (magnitude>0).all()
                strength.append(array(magnitude))
                u=resize(w,t.ones_like(magnitude))
                check(errors,'unit',array(norm(u)-1))
                directions={'plus':u,'minus':-u,'wrong':u.roll(24,0)}
                for (name,sign),v in probe.items():
                    advance(*args,v,rec,write_delta=directions[sign] if k<windows[name][1] else None)
                del w,u,other,near,directions
            del kv,args
        # Readout curves after sealing only; actual intervention endpoints are never passed to fit.
        if k>=14:lens.append(array(last_score(ref[:,-1])))
        s.log('B'+str(k),int(np.interp(k+1,[0,14,depth],[1,23,98])))
    outputs={k:array(last_score(v[:,-1]))for k,v in live.items()}
    for (name,sign),v in probe.items():outputs[name+sign]=array(last_score(v[:,-1]))
    outputs['base']=array(s.score(x,p))
    check(errors,'end',array(last_score(replay[:,-1]))-outputs['base'])
    assert all(np.isfinite(v).all() for v in outputs.values())
    np.savez(s.out/'arms.npz',**outputs,lens=np.array(lens),strength=np.array(strength))
    write(s.out/'audit.json',dict(errors=errors,windows=windows,n=len(rows),edges=len(rec),host=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
