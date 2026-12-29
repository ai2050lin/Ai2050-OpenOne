"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4712_run import *
from p4703_run import step
import importlib,gc
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'repair.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/(tag[0]+'_cue')
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4712);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4712,seal=sha(R/'repair.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
    src=R/tag[0]
    for name,d in read(src/'done.json').items():assert sha(src/name)==d
    ref=np.load(src/'arms.npz')
    ref0=np.load(src/'test.npz')
    sel=np.where((np.arange(N)&4)!=0)[0]
    rows=[doc['rows'][FIT+i]for i in sel]
    x,p=runner.inputs([z['ids']for z in rows]);n=len(rows)
    ci=ar(n);other=ci^4
    assert np.array_equal(sel[np.arange(n)^4],sel^8)
    assert all([i-s.W for i,(a,b) in enumerate(zip(z['ids'],rows[j^4]['ids']))if a!=b]==[-49] for j,z in enumerate(rows))
    assert np.array_equal(np.asarray([r['active']for r in rows])[np.arange(n)^4],1-np.array([r['active']for r in rows]))
    depth=describe(tag)['blocks']
    trace=[];keys=['mark','rest','all','early']
    cues={'early':x[:,-11:-10].clone()}
    for k in range(depth):
        if k==8:
            for label in keys[:-1]:cues[label]=x[:,-11:-10].clone()
        if k==14:
            paths={a+l:t.cat([x[ci^1 if l=='H'else ci,-10:-4],x[:,-4:]],1)for a in keys+['orig','swap'] for l in 'HV'}
        with s.layers(k)as(block,):
            kv,_=natural(block,x)
            if k<26:
                att=block.self_attn
                own=kv[0][:,:,-11];dk=own[other]-own
                # Indices are explicit. A single word differs between prefixes; later K/V may encode it.
                marker=tuple(v.clone()for v in kv)
                for a,b in zip(marker,kv):
                    a[:,:,-49]=b[other,:,-49]
                    check(err,'markerSource',a[:,:,-49]-b[other,:,-49])
                if k>=8:
                    rest=tuple(v[other]for v in kv)
                    for a,b in zip(rest,kv):a[:,:,-49]=b[:,:,-49]
                    both=tuple(v[other]for v in kv)
                new={};buf=[]
                for name,h in cues.items():
                    a=att.k_proj(block.input_layernorm(h)).view(n,1,-1,att.head_dim)
                    if hasattr(att,'k_norm'):a=att.k_norm(a)
                    a=a.transpose(1,2)
                    key=importlib.import_module(att.__module__).apply_rotary_pos_emb(a,a,*span(n,-11,1)[2])[0][:,:,0]
                    new[name]=key
                    if k>=8:buf.append(align(key-own,dk))
                    store=marker if k<8 or name=='mark' else rest if name=='rest' else both if name=='all' else kv
                    cue_step(block,store,h,'native')
                if k>=8:
                    interaction=new['all']-new['mark']-new['rest']+own
                    buf.append(align(interaction,dk))
                    trace.append(array(t.stack(buf,1)))
                    del both,rest
                del marker
            if k>=14:
                for name,h in paths.items():
                    a=name[:-1]
                    key=None if k>=26 or a=='orig' else own[other] if a=='swap' else new[a]
                    suffix(block,kv,h,ci,key=key,val=kv[1][ci^1,:,-11]if name[-1]=='V'else None)
        s.log('source B'+str(k),int(99*(k+1)/depth))
    out={a:array(last_score(h[:,-1]))for a,h in paths.items()}
    for l in 'HV':
        check(err,'clean'+l,out['orig'+l]-ref0[l][sel])
        check(err,'swap'+l,out['swap'+l]-ref['swap'+l])
        check(err,'oldmark'+l,ref['mark'+l]-ref0[l][sel])
    assert all(np.isfinite(v).all()for v in out.values())
    np.savez(s.out/'sources.npz',**out,trace=np.stack(trace,1),sel=sel)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
