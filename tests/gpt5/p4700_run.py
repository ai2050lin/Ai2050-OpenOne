"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4700_predict import *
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
        t.manual_seed(4700);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4700,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
    mainrows=doc['rows'];rows=mainrows+doc['cal']
    rec,don=gpu(doc['edges']).T
    n=len(rec)
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows])
    idx=ar(len(rows))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    lo,hi=[gpu([row[key]for row in rows])for key in ['lo','hi']]
    assert (hi[rec]<=slots[rec,0]).all() and (hi[rec]==hi[don]).all() and (p[rec]==p[don]).all()
    span=(ar(s.W)[None,:]>=lo[:,None])&(ar(s.W)[None,:]<hi[:,None])
    rot=tuple(v[0,slots]for v in s.rot)
    errors={};depth=len(s.net.model.layers)
    assert depth==describe(s.tag)['blocks']
    windows={'dynamic':(14,depth),'end12':(depth-18,depth-12),'end6':(depth-12,depth-6)}
    live={};swap={}
    s.log('start',1)
    for k in range(depth):
        h=x[idx[:,None],slots]
        if k in (0,8,14):
            check_write(R,2<<30)
            pooled=t.bmm(span[:,None].float(),x)/span.sum(1)[:,None,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled,x[idx,hi-1][:,None],h],1)[:n]))
        if k==14:
            fit(s.tag,s.out,doc)
            s.log('locked',24)
            replay=h.clone()
            # Reverse only cue, only label assignment, both, or wording.
            # Also change focus with the alternative wording.
            for label,change in [('cue',2),('layout',4),('both',6),('style',1),('transfer',3)]:
                source=rec^(change*4)
                assert (p[source]==p[rec]).all()
                parts=['all','last','first3'] if label in ('cue','layout') else ['all']
                for part in parts:
                    patch=h[rec]
                    pos=slice(-1,None) if part=='last' else slice(0,3) if part=='first3' else slice(None)
                    patch[:,pos]=h[source,pos]
                    for arm in (['base','dynamic','end12','end6'] if part=='all' and label in ('cue','layout') else ['base','dynamic']):
                        swap[label+'_'+part+'_'+arm]=(patch.clone(),arm)
            for offset in (2,3):live['donor'+str(offset)]=h[rec]
        for name,(a,b) in windows.items():
            if k==a:live[name]=h[rec]
        with s.layers(k)as (block,):
            mem=[]
            for st in range(0,len(x),32):
                part=x[st:st+32]
                cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                args=(block,kv,slots,mask,rot,rows)
                advance(*args,replay,idx)
                ref=x[idx[:,None],slots]
                check(errors,'replay',array((replay-ref)/(1+ref.abs())))
                for name,v in live.items():
                    j=rec^int(name[-1]) if name.startswith('donor') else (don if k<windows[name][1] else None)
                    advance(*args,v,rec,j)
                for v,arm in swap.values():
                    advance(*args,v,rec,don if arm!='base' and windows[arm][0]<=k<windows[arm][1] else None)
                del kv,args,ref
            del mem,cache
        s.log('B'+str(k),int(np.interp(k+1,[0,14,depth],[1,23,98])))
    outputs={k:array(last_score(v[:,-1]))for k,v in live.items()}
    outputs.update({k:array(last_score(v[:,-1]))for k,(v,_)in swap.items()})
    truth=array(s.score(x,p))
    outputs['base']=truth[:n];outputs['cal']=truth[n:]
    check(errors,'end',array(last_score(replay[:,-1]))-truth)
    assert all(np.isfinite(v).all() for v in outputs.values())
    np.savez(s.out/'arms.npz',**outputs)
    write(s.out/'audit.json',dict(errors=errors,windows=windows,n=len(rows),edges=len(rec),host=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
