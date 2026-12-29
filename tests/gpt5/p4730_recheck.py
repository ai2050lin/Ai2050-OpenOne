from pathlib import Path
from p4730_identity import *
from p4726_retry import s,t,runner,cpu,gpu,ar,last_score,platform,traceback,run_serial
root=R;R=root/'recheck'
def prepare():
    check_write(root,1<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    pairset=set()
    for tag in MODELS:
        for lst in read(root/tag/'identity.json')['contrasts'].values():pairset.update(tuple(x)for x in lst)
    names=sorted(set(i for p in pairset for i in p))
    assert pairset
    write(R/'pairs.json',sorted(pairset))
    for tag,m in MODELS.items():
        doc=read(root/f'{tag}.json');tok=Tokenizer.from_file(str(m/'tokenizer.json'))
        rows=[]
        for i in names:
            for j in range(2):
                v=screen[i]['n' if j==0 else 'alias']
                qs=[doc['rows'][k]['text']for k in doc['screen'][4*i+2*j:4*i+2*j+2]]
                qs+=[f'What color are the flowers of {v}?\nAnswer:',f'The flowers of {v} are usually']
                for q in qs:rows.append(dict(i=i,text=q,ids=tok.encode(q).ids))
        write(R/f'{tag}.json',dict(rows=rows,names=names,cols=doc['cols'],model=doc['model']))
    files=[*R.glob('*.json'),root/'recheck.md',Path(__file__).resolve(),root/'seal.json',*[root/k/'identity.json'for k in MODELS]]
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print('pairs',len(pairset),'names',len(names))
@t.no_grad()
def run(doc):
    x,p=runner.inputs([r['ids']for r in doc['rows']])
    D=doc['model']['blocks']
    for k in range(D):
        with s.layers(k)as(b,):
            for v in x.split(40):v.copy_(b(v,position_embeddings=s.rot,use_cache=False))
        s.log('B'+str(k),int(97*(k+1)/D))
    z=cpu(last_score(x[ar(len(p)),p])).reshape(-1,2,4,17)
    np.save(s.out/'logits.npy',z)
    names=doc['names']
    old=read(root/f'{s.tag}.json')
    a=np.load(root/s.tag/'base.npy')[np.array(old['screen']).reshape(-1,2,2)[names]]
    err=float(abs(a-z[:,:,:2]).max())
    assert err<.005 and np.array_equal(a[...,:11].argmax(-1),z[:,:,:2,:11].argmax(-1))
    def winner(u,i):
        b=u[...,:11];c=cats[i]
        return b[...,c]>np.delete(b,c,-1).max(-1)
    hits={i:winner(z[j],i)for j,i in enumerate(names)}
    results=[]
    for pair in read(R/'pairs.json'):
        h=np.stack([hits[v]for v in pair])
        results.append(dict(pair=pair,old=bool(h[:,:,:2].all()),new=bool(h[:,:,2:].all()),all=bool(h.all()),hit=h.tolist()))
    write(s.out/'result.json',dict(error=err,results=results))
    print(s.tag,err,'all',sum(r['all']for r in results),flush=True)
def main(tag):
    check_write(R,10<<30)

    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4730);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4730,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='serial':run_serial(__file__)
    else:main(sys.argv[1])
