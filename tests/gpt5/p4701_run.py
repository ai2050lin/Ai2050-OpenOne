"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4701_panel import *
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
        t.manual_seed(4701);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4701,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
    rows=doc['rows'];n=len(rows)
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows+doc['cal']])
    idx=ar(len(x));allrec=ar(n);rec=allrec[allrec%4<2]
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    rot=tuple(v[0,slots]for v in s.rot)
    assert (p[rec]==p[0]).all()
    # Preserve the exact original cache. Each intervention changes only what the last four slots can read.
    at=p[rec,None]-9+ar(6)
    depth=len(s.net.model.layers);errors={}
    assert depth==describe(s.tag)['blocks']
    plans={'K':(1,1,0),'V':(1,0,1),'KV':(1,1,1),
           'neutral':(1,.5,.5),'restoreK':(1,0,.5),'restoreV':(1,.5,0),
           'restoreBoth':(1,0,0),'layout':(2,1,1),'role':(3,1,1),
           'order':(4,1,1),'ordinal':(5,1,1),'relation':(8,1,1),'cross':(9,1,1)}
    selected=ar(len(rec))
    live={};trace={}
    s.log('start',1)
    for k in range(depth):
        if k in (0,4,8,14,20,26,depth-1):
            check_write(R,2<<30)
            # Average six positions; also save each position's role contrast energy separately.
            data=x[rec[:,None],at]
            v=data.reshape(-1,4,2,2,2,6,s.H)
            # groups x (relation,order) x assignment x cue x 2 subjects x 6 x H
            signs=gpu([[1,-1],[-1,1]]).float()[None,None,:,:,None,None,None]
            e=(v*signs).mean((2,3)).square().sum(-1)
            den=(v-v.mean((2,3),keepdim=True)).square().sum(-1).mean((2,3))
            trace['six'+str(k)]=array(t.stack([e,den],-1))
            last=x[rec,p[rec]].reshape(-1,4,2,2,2,1,s.H)
            trace['last'+str(k)]=array(t.stack([(last*signs).mean((2,3)).square().sum(-1),
                        (last-last.mean((2,3),keepdim=True)).square().sum(-1).mean((2,3))],-1))
            del data,v,signs,e,den,last
        if k==14:
            h=x[idx[:,None],slots]
            live={key:h[rec] for key in plans}
            names=[h[allrec]for _ in range(3)]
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
                for key,(change,wk,wv)in plans.items():
                    src=rec^(4*change)
                    # Local copy in original row order; Prefix uses original indices.
                    use=list(kv)
                    for dim,w in enumerate((wk,wv)):
                        if not w:continue
                        orig=kv[dim].transpose(1,2)
                        val=orig[src[:,None],at]
                        if w==.5:val=(val+orig[rec[:,None],at])*.5
                        use[dim]=kv[dim].clone()
                        use[dim].transpose(1,2)[rec[:,None],at]=val
                    advance(block,use,slots,mask,rot,rows,live[key],rec)
                    del use
                ref=x[rec[:,None],slots[rec]]
                check(errors,'replay',array((live['restoreBoth']-ref)/(1+ref.abs())))
                for offset,branch in enumerate(names,1):
                    advance(block,kv,slots,mask,rot,rows,branch,allrec,allrec^offset)
                del kv,ref,orig,val
            del mem,cache
        s.log('B'+str(k),int(1+97*(k+1)/depth))
    outputs={key:array(last_score(v[:,-1])) for key,v in live.items()}
    outputs['donors']=np.stack([array(last_score(v[:,-1])) for v in names],1)
    raw=array(s.score(x,p))
    outputs.update(base=raw[:n],cal=raw[n:],rec=array(rec).astype(int))
    check(errors,'end',outputs['restoreBoth']-outputs['base'][outputs['rec']])
    assert all(np.isfinite(v).all()for v in outputs.values())
    np.savez(s.out/'arms.npz',**outputs)
    np.savez(s.out/'trace.npz',**trace)
    write(s.out/'audit.json',dict(errors=errors,n=n,plan=plans))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
