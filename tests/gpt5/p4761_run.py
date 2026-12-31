"""P4761 matched angular rescue and independent KV routing during prefill/decoding."""
from p4759_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,Cache,step,Append,equal,norm
from p4761_panel import *
G=sum(len(ii)for a,ii in free)
def edits(x,p,idx):
    v=x[:2*N:2,p];i=ar(N)
    d=v[i^1]-v;z=t.zeros_like(v);h=d/norm(d)
    donors=x[2*N+ar(6*N),idx].reshape(N,3,2,s.H)
    base=donors[:,:,0]-donors[:,:,1]
    a,b,c=(base-base[i^1]).unbind(1)
    raw=t.stack([a,b,c,t.randn_like(v)])
    tangent=raw-(raw*h).sum(-1,keepdim=True)*h
    assert float(norm(tangent).min())>1e-7
    e=equal(tangent,d)*(.75**.5)
    levels=t.stack([z]+[d]*16+[.5*d+w for w in e]+[.5*d+sg*w for sg in [-1,.1,-.1]for w in e[1:3]]+[d])
    err=0
    for u,r in [(levels[17:23],1.),(levels[23:27],(.25+.0075)**.5)]:
        for y in (u,u-d):
            err=max(err,float((norm(y)/norm(d)-r).abs().max()))
    assert err<1e-4
    np.savez(s.out/'edits.npz',delta=cpu(d),donors=cpu(raw),basis=cpu(e),match=err)
    y=x[:2*N][None].expand(len(A),-1,-1,-1).contiguous()
    y[:,:,p]+=levels.repeat_interleave(2,1)
    y[-1,:,p]-=d.repeat_interleave(2,0)
    return y
class Patch:
    def __init__(self,p,ref):self.p=p;self.ref=ref
    def update(self,k,v,*args,**kwargs):
        if self.ref is not None:
            for x,y in zip((k,v),self.ref):x[:,:,self.p]=y
        self.full=(k,v)
        return k,v
def runblock(b,u,j,p,checks):
    q=p+1;causal=ar(s.W)[:,None]>=ar(s.W)[None,:]
    mem={};frozen={};err=[]
    for a,y in enumerate(u):
        edge=2<=a<=16 and j>=14
        if edge:
            prompt,g=A[a][1],A[a][3]
            parent=A.index('p'+prompt+'g'+prompt)
            src=[int(g not in (flag,'B')) for flag in 'KV']
        keep=any(a==n for n,_ in free)
        kv=[];target=[]
        for ix,z in enumerate(y.split(48)):
            sl=slice(ix*48,ix*48+len(z))
            patch=Patch(p,tuple(frozen[f][k][sl]for k,f in enumerate(src))if edge else None)
            z.copy_(b(z,position_embeddings=s.rot,past_key_values=patch,attention_mask=causal[None,None],use_cache=False))
            if edge:
                # No changes to the target itself. q is independent of this block's output at earlier positions.
                z[:,:q]=u[1,sl,:q]
                if prompt!=g:z[:,q]=u[parent,sl,q]
            if a<2:target.append(tuple(h[:,:,p].contiguous()for h in patch.full))
            if keep:kv.append(tuple(h[::2,:,:q+1].contiguous()for h in patch.full))
        if a<2:frozen[a]=tuple(t.cat(c)for c in zip(*target))
        if keep:
            mem[a]=tuple(t.cat(c)for c in zip(*kv))
            if edge:
                for k,f in enumerate(src):assert t.equal(mem[a][k][:,:,p],frozen[f][k][::2])
    for key in '0KVB':
        sel=[A.index('p'+key+'g'+v)for v in '0KVB']
        err.append(float((u[sel,:,q]-u[sel[0],:,q]).abs().max()))
    checks.append([float((u[0]-u[-1]).abs().max()),float((u[:,::2,:q+1]-u[:,1::2,:q+1]).abs().max()),float((u[1:17,:,:q]-u[1,:,:q]).abs().max()),max(err)])
    assert max(checks[-1])<.03,checks[-1]
    return tuple(t.cat([mem[a][m]for a,_ in free])for m in (0,1)),np.stack([cpu(norm(x[::2]-y[::2]))for x,y in zip(frozen[0],frozen[1])])
def output(u,ids,m,q):
    head=s.load('lm_head.weight')
    lp=t.zeros(len(A),2*N,ids.shape[-1],device='cuda')
    first=[];logits=[]
    for a,y in enumerate(u):
        z=y[:,q:].reshape(-1,s.H)
        for sl in t.where(m.flatten())[0].split(256):
            val=s.net.model.norm(z[sl])@head.T
            lp[a].view(-1)[sl]=val.gather(1,ids.flatten()[sl,None])[:,0]-val.logsumexp(-1)
        val,idx=(s.net.model.norm(y[::2,q])@head.T).topk(8)
        first.append(cpu(idx));logits.append(cpu(val))
    first=np.stack(first)
    np.savez(s.out/'phrases.npz',first=first,logits=np.stack(logits),lp=cpu(lp),tokens=cpu(ids),mask=cpu(m))
    return np.concatenate([first[a,i,0]for a,i in free])
def decode(seq,mem,p,D):
    q=p+1
    resp=[ [int(i)]for i in seq]
    for n in range(1,8):
        x,_=runner.inputs([[0]*(q+n)+[r[-1]]for r in resp]);x=x[:,-1:].contiguous()
        rot=tuple(v[:,-1:]for v in s.rot)
        for j in range(D):
            bank=mem.pop(j)
            if n==1 and j<8:bank=tuple(t.cat([v[gpu(ii)]for _,ii in free])for v in bank)
            assert bank[0].shape[2]==q+n
            with s.layers(j)as(b,):
                mask=t.ones(G,1,1,q+n+1,dtype=t.bool,device='cuda')
                c=Append(bank,0)
                x=b(x,position_embeddings=rot,past_key_values=c,attention_mask=mask,use_cache=False)
                mem[j]=c.full
                del bank,c
            if j%16==0:s.log(f'free{n+1} B{j}',49+int(50*(n-1+j/D)/7))
        t.cuda.empty_cache()
        head=s.load('lm_head.weight')
        ids=t.cat([(s.net.model.norm(v[:,0])@head.T).argmax(-1)for v in x.split(96)])
        del head,x
        for r,w in zip(resp,cpu(ids)):r.append(int(w))
        write(s.out/'free.json',dict(steps=n+1,tokens=resp))
        t.cuda.empty_cache()
@t.no_grad()
def work(doc):
    rr=doc['rows'];D=doc['model']['blocks'];L=doc['L'];q=len(rr[0]['ids'])-1;p=q-1
    seq=[r['ids']+z[:-1]for r in rr for z in r['defs']]+[d for r in rr for d in r['ds']]
    tails=[z for r in rr for z in r['defs']]
    ids=gpu([u+[0]*(L-len(u))for u in tails]);mask=ar(L)[None,:]<gpu([len(z)for z in tails])[:,None]
    x,_=runner.inputs(seq);assert s.W==q+L
    idx=gpu([len(d)-2 for d in seq[2*N:]])
    baseline=[];banks={};points=[0,1,4,8,14,20,D-3,D];checks=[];kv=[];dist=[]
    for j in range(D+1):
        if j in points:
            if j<=8:
                h=t.cat([x[:2*N:2,p],x[2*N+ar(6*N),idx]])
                np.save(s.out/f'h{j}.npy',cpu(h));del h
            else:np.save(s.out/f'h{j}.npy',cpu(u[:,::2,[p,q]]))
        if j==8:
            ref=x[:2*N].clone();u=edits(x,p,idx);del x
        if j>=8:dist.append(cpu((u[:,::2,p:q+1]-u[0,::2,p:q+1]).square().mean(-1).sqrt()))
        if j==D:break
        with s.layers(j)as(b,):
            if j<8:
                allkv=step(b,x,s.rot,q+1);banks[j]=tuple(v[:2*N:2].contiguous()for v in allkv);del allkv
            else:
                step(b,ref,s.rot)
                banks[j],stats=runblock(b,u,j,p,checks);kv.append(stats)
                baseline.append(float((ref-u[0]).abs().max()))
                assert baseline[-1]<.03,baseline[-1]
        s.log('B'+str(j),int(46*(j+1)/D))
    np.savez(s.out/'trace.npz',kv=np.stack(kv),rms=np.stack(dist))
    write(s.out/'audit.json',dict(points=points,checks=checks,baseline=baseline,peak=max(max(baseline),float(np.max(checks)))))
    first=output(u,ids,mask,q)
    del u,ref
    t.cuda.empty_cache();s.log('full phrases',48)
    decode(first,banks,p,D)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4761);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4761,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);t.cuda.empty_cache();s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
