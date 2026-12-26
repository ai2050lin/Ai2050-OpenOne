from p4637_base import *
from p4612_base import R
import traceback
L=P/'p4638'
def seal38():
    check_write(L,12<<30)
    assert not (L/'seal.json').exists() and sha(I/'final.json')=='d2620afe1e86784c8dea19ecf915cd66c5d3df52096dfb9987a3fdaaf353741d'
    for k,h in read(I/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(I/'seal.json')
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    doc=read(I/'design.json');r=doc['rows'];old={o['id']for o in r};ff={o['group']for o in r if not o['train']}
    pool=read(D/'pool.json');count=Counter()
    for i in sorted(range(len(pool)),key=lambda j:key36(('4638',j))):
        o=pool[i];c=o['gold']
        if o['k'] or o['id']in old or o['family']not in ff or count[c]>=24:continue
        count[c]+=1
        r.append(dict(i=i,id=o['id'],name=o['names'][0],genus=o['genus'],group=o['family'],form=0,gold=c,origin='unused37',train=False))
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    for o in r:
        a,b='Species record\n','\nBloom colour is typically'
        o['n']=len(enc(o['name']));o['text']=a+o['name']+b;o['ids']=enc(o['text'])
        assert o['ids']==enc(a)+enc(o['name'])+enc(b) and len(o['ids'])==o['n']+9
    for k in ['id','genus','group','name']:assert not {o[k]for o in r if o['train']}&{o[k]for o in r if not o['train']}
    write(L/'design.json',doc);print(len(r),count)
    for f in [L/'protocol.md',L/'design.json',I/'final.json',Path(__file__),*L.parent.parent.glob('p4637*.py')]:files[str(f.relative_to(ROOT))]=sha(f)
    write(L/'seal.json',files)
def launch(fn):
    def run():
        for k,h in read(L/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in L.parent.parent.glob('p4638*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn(read(L/'design.json'))
    start(run)
def valid(stage):
    p=L/stage
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    return p
def start(run):
    B=L
    tag,stage=sys.argv[1:3]
    assert tag in ('glm','qwen')
    s.tag=tag;s.folder=Q if tag=='qwen'else G
    check_write(B,(6 if stage.startswith('test') else 4)*2**30)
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
if __name__=='__main__':seal38()
