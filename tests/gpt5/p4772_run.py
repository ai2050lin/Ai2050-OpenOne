"""Full-vocabulary greedy decoding, native path measurements at the prompt colon."""
from p4762_run import s,t,runner,cpu,gpu,ar,step,last,platform,traceback
from p4759_run import Append
from p4772_panel import *
def run(fn,name):
    for seal in ['seal']:
        for f,h in read(R/(seal+'.json')).items():assert sha(ROOT/f)==h,f
    if name!='main':
        for f,h in read(R/(name+'_seal.json')).items():assert sha(ROOT/f)==h,f
    check_write(R,6<<30)
    s.tag='llama';s.folder=MODELS[s.tag];s.out=R/name
    doc=read(R/'llama.json');assert describe(s.tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease(),t.no_grad():
        s.out.mkdir(exist_ok=False)
        s.start=time.time();t.manual_seed(4772);t.set_float32_matmul_precision('highest')
        write(s.out/'plan.json',dict(model=s.tag,when=time.strftime('%F %T'),seed=4772,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            fn(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
