"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4710_predict import *
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'supplement.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/'glm_k'
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4710);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4710,seal=sha(R/'supplement.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
def energy(x):return x.square().flatten(1).sum(-1)
def gradients(x):
    n=len(x);ii=ar(n)
    return x[ii^1]-x


@t.no_grad()
def run(doc,tag,err):
    assert tag=='glm'
    rows=doc['rows'];sel=[i for i in range(576)if i%8<2]
    assert len(sel)==144
    for j,i in enumerate(sel):
        assert sel[j^2]==i^8
        assert rows[i]['ids'][-11]==rows[sel[(j+72)%144]]['ids'][-11]
    x,p=runner.inputs([rows[i]['ids']for i in sel])
    assert s.W==40 and (p==39).all()
    ii=ar(144);coord=(29+ar(1))[None].expand(144,-1)
    idx=(30+ar(10))[None].expand(144,-1)
    span=(idx,ar(40)[None,None,None,:]<=idx[:,None,:,None],tuple(v[0,idx]for v in s.rot))
    keys=[str(i)for i in range(8)]+['angle','scale','noise','other']
    trace=[]
    for k in range(40):
        if k%5==0:check_write(R,2<<30)
        if k==14:
            def base(l):return t.cat([x[ii^1 if l=='H'else ii,-10:-4],x[:,-4:]],1)
            paths={q+l:base(l)for q in keys for l in ['B','H','V']}
        with s.layers(k)as(block,):
            cache=Cache()
            x=block(x,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
            if k>=14:
                K,V=cache.full
                a=K[:,:,29];b=a[ii^2];d=b-a
                na=a.norm(dim=-1,keepdim=True);nb=b.norm(dim=-1,keepdim=True)
                same=b*na/nb;scale=a*nb/na
                rd=d[:,:,t.randperm(a.shape[-1],device=x.device)]
                check(err,'noise',(energy(rd)-energy(d))/(1+energy(d)))
                check(err,'angle',(energy(same)-energy(a))/(1+energy(a)))
                check(err,'scale',(energy(scale)-energy(b))/(1+energy(b)))
                other=d[(ii+72)%144]
                trace.append(array(t.stack([energy(d),energy(a),energy(b),energy(scale-a),energy(other),
                    (other*d).sum((1,2))],1)))
                alt={'angle':same,'scale':scale,'noise':a+rd,'other':a+other}
                val=V[:,:,29].unsqueeze(1)
                bit=1 if k<20 else 2 if k<26 else 4
                for q in keys:
                    u=K.clone()
                    u[:,:,29]=alt[q]if q in alt else b if int(q)&bit else a
                    for l in ['B','H','V']:
                        step(block,(u,V),ii,paths[q+l],span,(coord,coord),'none',val[ii^1]if l=='V'else val)
        s.log('K B'+str(k),int(98*(k+1)/40))
    out={k:array(last_score(h[:,-1]))for k,h in paths.items()}
    ref=np.load(R/'g/arms.npz')
    for a1,b1 in [('0B','zero'),('0H','0'),('0V','1'),('7B','cueKbase'),('7H','cueKH'),('7V','cueKV')]:
        check(err,'replay'+a1,out[a1]-ref[b1][sel])
    assert all(np.isfinite(x).all()for x in out.values())
    np.savez(s.out/'controls.npz',**out,trace=np.stack(trace),sel=sel)
if __name__=='__main__':main('glm')
