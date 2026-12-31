"""P4791. GlmForCausalLM has pre-MLP RMSNorm and direct residual addition."""
from p4791_verify import *
R=R/'discovery'
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
from research_models import run_serial
import traceback,platform,psutil,os
MAX=18
@t.no_grad()
def work(doc):
    x,p=runner.inputs(doc['seq']);W=s.W;cache=cache_weights()
    first='model.layers.36.'
    proj=s.load(first+'mlp.gate_up_proj.weight',t.tensor([1925,1925+13696]))*s.load(first+'post_attention_layernorm.weight')[None]
    out={}
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    for j,b in enumerate(s.net.model.layers):
        b.load_state_dict({k:take(v)for k,v in cache[j].items()},assign=True)
        assert type(b).__name__=='GlmDecoderLayer'
        zs=[]
        for start in range(0,len(x),32):
            sl=slice(start,start+32);h=x[sl];i=ar(len(h))
            hooks=[]
            if j>=29:hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:zs.append(args[0][i,p[sl]])))
            try:h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
            finally:
                for hook in hooks:hook.remove()
        if j>=29:
            z=t.cat(zs)
            w=b.mlp.down_proj.weight
            if j==36:
                orig=np.load(old/'glm/trace.npz')
                assert abs(cpu(z[:,1925])-orig['z0'][2,:,orig['keep'].tolist().index(1925)]).max()<.001
                out['target']=cpu(z[:,1925])
            else:
                out[f'z{j}']=cpu(z)
                out[f'proj{j}']=cpu(proj@w)
                out[f'norm{j}']=cpu(w.norm(dim=0))
        b.to_empty(device='meta')
        if j%5==4 or j>=29:progress(10+int((j+1)*88/37),'prefill B'+str(j))
        if j==36:break
    down=s.load(first+'mlp.down_proj.weight')[:,[1925,7888]]
    fixed=s.net.model.norm.weight[:,None]*down
    with s.safe_open(s.folder/s.index['lm_head.weight'],framework='pt',device='cpu')as f:
        head=f.get_tensor('lm_head.weight')
        out['static']=cpu(t.cat([head[k:k+8192].cuda().float()@fixed for k in range(0,len(head),8192)]))
    np.savez(s.out/'native.npz',**out)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4791);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4791,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    go('glm')
