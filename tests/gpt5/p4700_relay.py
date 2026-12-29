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
    old.verify(R/'relay_seal.json')
    s.out=R/('relay_'+tag[0])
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
    # Focus on only, both layouts and both cues; paired input differs at one token.
    rows=[r for r in doc['rows']if r['frame']%2==0]
    n=len(rows)
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows])
    idx=ar(n);j=idx^4
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    rot=tuple(v[0,slots]for v in s.rot)
    tokenIDs=gpu([r['ids'] for r in rows])
    assert (tokenIDs.ne(tokenIDs[j]).sum(1)==1).all()
    loc=tokenIDs.ne(tokenIDs[j]).long().argmax(1)
    assert (loc==p-10).all()
    errors={};depth=len(s.net.model.layers)
    assert depth==describe(s.tag)['blocks']
    live={}
    s.log('start',1)
    for k in range(depth):
        if k in (14,20,26):
            check_write(R,1<<30)
            h=x[idx[:,None],slots]
            live['state'+str(k)]=h[j]
            if k==14:
                for key in ['cue','relay','cache','sameWord','sameRole']:live[key]=h.clone()
                live['complete']=h[j]
            del h
        with s.layers(k)as (block,):
            mem=[]
            for st in range(0,len(x),32):
                part=x[st:st+32]
                cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                for key,branch in live.items():
                    if key.startswith('state'):use=kv
                    else:
                        src=idx^({'sameWord':8,'sameRole':12}.get(key,4))
                        at=loc[:,None]
                        if key!='cue':
                            at=loc[:,None]+ar(7 if key in ('cache','complete')else 6)+(0 if key in ('cache','complete')else 1)
                        use=tuple(v.clone()for v in kv)
                        for val,orig in zip(use,kv):
                            val.transpose(1,2)[idx[:,None],at]=orig.transpose(1,2)[src[:,None],at]
                    advance(block,use,slots,mask,rot,rows,branch,idx)
                    del use
                check(errors,'complete',array((live['complete']-x[j[:,None],slots])/(1+x[j[:,None],slots].abs())))
                del kv
            del mem,cache
        s.log('B'+str(k),int(1+97*(k+1)/depth))
    outputs={key:array(last_score(v[:,-1]))for key,v in live.items()}
    outputs['base']=array(s.score(x,p))
    check(errors,'end',outputs['complete']-outputs['base'][np.arange(n)^4])
    main=np.load(R/s.tag[0]/'arms.npz')
    sel=np.arange(n*2)//4%2==0
    check(errors,'base',outputs['base']-main['base'][sel])
    check(errors,'state14',outputs['state14']-main['cue_all_base'][sel])
    assert all(np.isfinite(v).all()for v in outputs.values())
    np.savez(s.out/'arms.npz',**outputs)
    write(s.out/'audit.json',dict(errors=errors,n=n,relaySeal=sha(R/'relay_seal.json')))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
