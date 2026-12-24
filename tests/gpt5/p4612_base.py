from p4609_panel import *
import p4609_stream as s
from p4609_stream import t,np
import os,traceback
U=P/'p4611'
B=P/'p4612'
A=P/'p4602'
def seal():
    check_write(B,12*2**30)
    assert not (B/'seal.json').exists()
    assert sha(U/'final.json')=='07ca5277f1c9c14ea421b9595bda5605165c2d4b5cc07ced4792c15298060fe0'
    assert sha(A/'final.json')=='919a4ebca93fde2e26a9958ae267b404281131d85758a878386082c6a6a0ed29'
    seq={k:h for k,h in read(R/'seal.json').items()if 'Qwen3-14B' in k}
    assert len(seq)>10
    for src in [U,R]:
        for f,h in read(src/'final.json')['files'].items():assert sha(ROOT/f)==h,f
    for p in [A/'panel.json',*[A/'grad1/local'/k for k in ['d.npy','a.npy','kernel.npy']]]:
        seq[p.relative_to(ROOT).as_posix()]=read(A/'final.json')['files'][p.relative_to(ROOT).as_posix()]
    for k,h in seq.items():
        assert sha(ROOT/k)==h,k
        print(time.strftime('%T'),k,flush=True)
    for f in [U/'final.json',R/'final.json',A/'final.json',B/'protocol.md',Path(__file__)]:
        seq[str(f.relative_to(ROOT))]=sha(f)
    write(B/'seal.json',seq)
def start(run):
    tag,stage=sys.argv[1:3]
    assert tag in ('glm','qwen')
    s.tag=tag;s.folder=Q if tag=='qwen'else G
    check_write(B,12*2**30)
    s.out=B/stage;s.out.mkdir()
    s.doc=read(R/(tag+'.json'));s.cols=s.doc['colors']
    assert sha(B/'protocol.md')==read(B/'seal.json')[str((B/'protocol.md').relative_to(ROOT))]
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        t.manual_seed(4612);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4612,seal=sha(B/'seal.json'),code={f.name:sha(f)for f in Path(__file__).parent.glob('p4612_*.py')},docs={f.name:sha(f)for f in B.glob('*.md')},gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            assert len(s.net.model.layers)==40
            run()
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
def inputs(rows):
    s.W=w=max(len(r) for r in rows)
    rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
    s.rot=rope(t.empty(1,w,s.H,device='cuda'),t.arange(w,device='cuda')[None])
    last=t.tensor([len(r)-1 for r in rows],device='cuda')
    ids=t.tensor([r+[0]*(w-len(r))for r in rows])
    return s.load('model.embed_tokens.weight',ids),last
def verify(stage):
    d=B/stage
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    return d
def pref():
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    return [[]]+[tok.encode(a+'\n'+b+'\n').ids for a,b in [('Index','Entry'),('Entry','Index'),('Index','Index'),('Entry','Entry')]]
if __name__=='__main__':seal()
