"""Local streamed forward, position-pair gradient kernel and independent parameter copies."""
from p4609_panel import *
import os,contextlib,traceback
os.environ.update(HF_HUB_OFFLINE='1',USE_PYTORCH_KERNEL_CACHE='0')
import numpy as np,torch as t,transformers as tr
from safetensors import safe_open
from shared.dist_protocol.mechanism_trace import GpuLease
from p4469_cuda import memory
def launch(fn):
    global tag,out,folder,doc,W,H,rr,last,mask,cols,net,rot,index,start
    tag,stage=sys.argv[1:3];assert tag in ['glm','qwen']
    check_write(R,20*2**30)
    out=R/stage;out.mkdir()
    folder=G if tag=='glm'else Q
    seal=read(R/'seal.json')
    for f in [R/'protocol.md',R/(tag+'.json'),Path(__file__).with_name('p4609_panel.py')]:
        assert sha(f)==seal[str(f.relative_to(ROOT))]
    doc=read(R/(tag+'.json'));rr=doc['rows'];W=34 if tag=='glm'else 33
    index=read(folder/'model.safetensors.index.json')['weight_map']
    with GpuLease():
        t.manual_seed(4609);t.set_float32_matmul_precision('highest')
        start=time.time()
        write(out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seal=sha(R/'seal.json'),code={f.name:sha(f)for f in Path(__file__).parent.glob('p4609*.py')},gpu=t.cuda.get_device_name(),python=sys.version,torch=t.__version__,tr=tr.__version__,offline=True))
        log('init',0)
        try:
            cfg=tr.AutoConfig.from_pretrained(folder,local_files_only=True)
            with t.device('meta'):net=tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            H=cfg.hidden_size
            assert len(net.model.layers)==40
            rope=type(net.model.rotary_emb)(config=cfg,device='cpu').cuda()
            rot=rope(t.empty(1,W,H,device='cuda'),t.arange(W,device='cuda')[None])
            cols=doc['colors']
            last=t.tensor([len(r['ids'])-1 for r in rr],device='cuda').view(32,16)
            mask=span(rr).view(32,16,W)
            fn()
            log('complete',100)
            write(out/'done.json',{f.name:sha(f)for f in out.iterdir() if f.is_file()})
        except Exception:
            (out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
def log(s,i):
    sec=time.time()-start
    line=f"{time.strftime('%F %T')} {s} {i}/100 elapsed={sec:.1f}s eta={sec*(100-i)/i if i else -1:.0f}s allocated={t.cuda.memory_allocated()/2**20:.0f} peak={t.cuda.max_memory_allocated()/2**20:.0f} shared={memory()} MiB"
    with (out/'progress.log').open('a',encoding='utf8')as h:print(line,file=h,flush=True)
    print(line,flush=True)
    check_write(out,2**30)
    assert sec<3500 and t.cuda.mem_get_info()[0]>900*2**20
def span(rows):
    return t.tensor([[r['start']<=i<r['end']for i in range(W)]for r in rows],device='cuda')
def pool(x,m):return (m.float().unsqueeze(-2)@x).squeeze(-2)/m.sum(-1,keepdim=True)
def load(k,idx=None):
    with safe_open(folder/index[k],framework='pt',device='cpu')as f:
        w=f.get_tensor(k)
        return (w if idx is None else w[idx]).cuda().float()
@contextlib.contextmanager
def layers(i,n=1):
    ls=[]
    try:
        for j in range(i,i+n):
            l=net.model.layers[j]
            l.load_state_dict({k:load(f'model.layers.{j}.'+k)for k in l.state_dict()},assign=True,strict=True)
            ls.append(l.requires_grad_(False))
        yield ls
    finally:
        for l in ls:l.to_empty(device='meta')
def block(l,x):
    return l(x,position_embeddings=tuple(v[:,:x.shape[1]]for v in rot),use_cache=False)
def tapped(l,x):
    hold=[]
    hook=l.mlp.down_proj.register_forward_pre_hook(lambda mod,args:hold.append(args[0]))
    try:return block(l,x),hold[0]
    finally:hook.remove()
def fwd(x,i,chunk=24):
    with layers(i)as ls:
        for h in x.split(chunk):h.copy_(block(ls[0],h))
def init_scores():
    global head
    net.model.norm.load_state_dict({'weight':load('model.norm.weight')},assign=True)
    head=load('lm_head.weight',sum(cols,[]))
def score(x,j):
    v=x[t.arange(len(x),device='cuda'),j]
    z=net.model.norm(v)@head.T
    return t.stack([a.logsumexp(-1)for a in z.split(list(map(len,cols)),-1)],-1)
def verify(stage):
    d=R/stage
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    p=read(d/'plan.json')
    assert p['model']==tag and p['seal']==sha(R/'seal.json')
    return d
@t.no_grad()
def early():
    if tag=='qwen':
        source=O/'assoc2/local'
        for name in ['h19','x0','x8']:
            f=source/(name+'.npy')
            assert sha(f)==read(O/'final.json')['files']['tests/gpt5/result/p4604/assoc2/local/'+f.name]
        x8=np.load(source/'x8.npy')[-512:,:,0].reshape(32,16,4,H).transpose(0,2,1,3)
        x0=np.load(source/'x0.npy')[-512:,0].reshape(32,16,H)
        np.savez(out/'early.npz',x8=x8,x0=x0)
        return
    ne=doc['neutral'];m=span(ne+rr)
    ids=t.tensor([r['ids']+[0]*(W-len(r['ids']))for r in ne+rr])
    x=load('model.embed_tokens.weight',ids);x0=pool(x,m)[256:].view(32,16,H)
    ref=x[256:257,:len(rr[0]['ids'])].clone()
    for j in range(7):
        with layers(j)as L:
            for h in x.split(24):h.copy_(block(L[0],h))
            ref=block(L[0],ref)
        log('prefix '+str(j),3+j*3)
    z=t.empty((32,4,16,W,H),device='cuda')
    keys=[];values=[];checks=[]
    with layers(7)as L:
        ref=block(L[0],ref)
        for i in range(32):
            sl=slice(i*8,i*8+8)
            h,u=tapped(L[0],x[sl])
            h=pool(h,m[sl]);a=pool(u,m[sl])
            b=a[:4].double();g=t.tensor([0,1,0,-1.],device='cuda',dtype=t.double)
            key=(b.T@t.linalg.solve(b@b.T,g)).float()
            assert float(abs(b@key.double()-g).max())<.0001
            v=(h[0]-h[2])*.5
            sham=v.roll(137);sham-=v*(v@sham)/(v@v);sham*=v.norm()/sham.norm()
            val=t.stack([v*0,v,-v,sham])
            keys.append(key);values.append(val);checks.append(a@key)
            y,w=tapped(L[0],x[256+16*i:272+16*i])
            z[i]=y[None]+(w@key)[None,:,:,None]*val[:,None,None,:]
    np.savez(out/'assoc.npz',key=t.stack(keys).cpu(),value=t.stack(values).cpu(),neutral=t.stack(checks).cpu())
    x8=pool(z,mask[:,None])
    np.savez(out/'early.npz',x8=x8.cpu(),x0=x0.cpu())
    del x,y,w,u
    for j in range(8,19):
        with layers(j)as L:
            for h in z.flatten(0,2).split(24):h.copy_(block(L[0],h))
            ref=block(L[0],ref)
        log('post '+str(j),30+(j-8)*6)
    err=float(abs(ref-z[0,0,:1,:ref.size(1)]).max())
    write(out/'check.json',dict(pad=err));assert err<.001,err
    np.save(out/'h19.npy',z.cpu().numpy())
