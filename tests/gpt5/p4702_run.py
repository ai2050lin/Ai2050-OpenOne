"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4702_panel import *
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
        t.manual_seed(4702);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4702,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
    rows=doc['rows'];n=len(rows);split=n//2
    s.init_scores()
    x,p=runner.inputs([row['ids']for row in rows+doc['cal']])
    idx=ar(len(x));allrec=ar(n);rec=allrec[split::2]
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    rot=tuple(v[0,slots]for v in s.rot)
    assert (p[:n]==p[0]).all()
    at=p[rec,None]-9+ar(6)
    depth=len(s.net.model.layers);errors={}
    assert depth==describe(s.tag)['blocks']
    # Physical name slots stay at their original absolute positions under reversal.
    first=p[:n]-37+5+8*(1-(allrec//16)%2)
    physical=first[:,None]+gpu([0,1,8,9])
    order=allrec//8%2
    focal=first+8*order
    assert (focal==gpu([a['lo']for a in rows])).all()
    six=at
    names=physical[rec]
    # XOR codes 8 order, 10 order and cue, 1 alternative experimental item.
    # name KV source, six V source; -1 for half-way contrast (both order swaps, same cue).
    plans={'replay':(0,0),'flip6':(0,2),'name':(8,0),
        'keep6':(0,8),'keepPair':(8,8),'keepWrong':(9,8),
        'turn6':(0,10),'turnPair':(8,10),'turnWrong':(9,10),
        'mid':(-1,-1),'restoreName':(0,-1),'restoreSix':(-1,0),
        'otherName':(1,0),'otherSix':(0,1),'otherPair':(1,1)}
    live={}
    s.log('start',1)
    for k in range(depth):
        if k in (8,14):
            check_write(R,2<<30)
            # Full width. Name rows in object order, not presentation order.
            z=t.stack([x[allrec,focal],x[allrec,focal+1],x[allrec,first+8*(1-order)+1],
                x[allrec,p[:n]-10],x[:n,int(p[0])-9:int(p[0])-3].mean(1),
                x[allrec,p[:n]-4],x[allrec,p[:n]]],1)
            np.save(s.out/f'hs{k}.npy',array(z))
            del z
        if k==14:
            h=x[idx[:,None],slots]
            live={key:h[rec] for key in plans}
            branch=h[allrec]
            del h
        with s.layers(k)as (block,):
            mem=[]
            for st in range(0,len(x),32):
                part=x[st:st+32];cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                for key,(cn,cs)in plans.items():
                    use=list(kv)
                    for dim in (0,1):
                        if not cn and (not dim or not cs):continue
                        use[dim]=kv[dim].clone()
                        src=kv[dim].transpose(1,2);dst=use[dim].transpose(1,2)
                        for pos,code in [(names,cn),(six,cs if dim else 0)]:
                            if not code:continue
                            val=src[(rec^(8 if code<0 else code))[:,None],pos]
                            if code<0:val=(val+src[rec[:,None],pos])*.5
                            dst[rec[:,None],pos]=val
                        del src,dst,val
                    advance(block,use,slots,mask,rot,rows,live[key],rec)
                    del use
                ref=x[rec[:,None],slots[rec]]
                check(errors,'replay',array((live['replay']-ref)/(1+ref.abs())))
                advance(block,kv,slots,mask,rot,rows,branch,allrec,allrec^1)
                del kv,ref
            del mem,cache
        s.log('B'+str(k),int(1+94*(k+1)/depth))
    # Score only train and the known selected side of the test. Do not read hidden destination logits.
    known=allrec[(allrec<split)|((allrec//2%4==0)|(allrec//2%4==3))]
    knownres=array(last_score(branch[known,-1])-last_score(x[known,p[known]]))
    np.savez(s.out/'inputs.npz',ix=array(known).astype(int),D=knownres)
    s.log('forecast',96)
    import subprocess
    subprocess.run([sys.executable,str(Path(__file__).with_name('p4702_predict.py')),s.tag],check=True)
    assert (s.out/'forecast.json').is_file()
    s.log('sealed',97)
    outputs={key:array(last_score(v[:,-1])) for key,v in live.items()}
    outputs['donor']=array(last_score(branch[:,-1]))
    raw=array(s.score(x,p))
    outputs.update(base=raw[:n],cal=raw[n:],rec=array(rec).astype(int))
    check(errors,'end',outputs['replay']-outputs['base'][outputs['rec']])
    check(errors,'input',outputs['donor'][array(known).astype(int)]-raw[array(known).astype(int)]-knownres)
    assert all(np.isfinite(v).all()for v in outputs.values())
    np.savez(s.out/'arms.npz',**outputs)
    write(s.out/'audit.json',dict(errors=errors,n=n,plan=plans))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
