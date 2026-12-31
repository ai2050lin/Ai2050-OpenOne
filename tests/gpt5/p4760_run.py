"""P4760: target state x live rereading, paired K/V replay, candidate and free decoding."""
from p4759_run import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,Cache,step,Append,equal,norm
from p4760_panel import *
G=sum(len(ii)for a,ii in free)
def edits(x,p):
    v=x[:2*N:2,p];w=x[2*N:,p];last=x[:2*N:2,p+1]
    i=ar(N);d=v[i^1]-v
    z=t.zeros_like(v)
    levels=t.stack([z,d,z,d,d,z,d+equal(-d[i^2],d),d+equal(w-w[i^1],d),equal(w-v,d),equal(t.randn_like(v),d),z,d])
    check=(levels[[6,7,8,9]]-t.stack([d,d,z,z]))
    err=float(((norm(check)-norm(d)).abs()/(1+norm(d))).max());assert err<.0001
    np.savez(s.out/'edits.npz',delta=cpu(levels),last=cpu(last[i^1]-last),match=err)
    y=x[:2*N][None].expand(len(A),-1,-1,-1).contiguous()
    y[:,:,p]+=levels.repeat_interleave(2,1)
    y[11,:,p]-=d.repeat_interleave(2,0)
    y[10,:,p+1]+=(last[i^1]-last).repeat_interleave(2,0)
    return y
class Patch:
    def __init__(self,original,p):self.original=original;self.p=p
    def update(self,k,v,*args,**kwargs):
        if self.original is not None:
            for x,y in zip((k,v),self.original):x[:,:,self.p]=y
        self.full=(k,v)
        return k,v
def runblock(b,u,j,p,checks):
    q=p+1;W=s.W;causal=ar(W)[:,None]>=ar(W)[None,:]
    forbid=causal.clone();forbid[q:,p]=False
    assert int((forbid^causal).sum())==W-q
    live=[];mem=[];frozen={};kvstats=[]
    for a,y in enumerate(u):
        kv=[];target=[]
        for ix,z in enumerate(y.split(48)):
            sl=slice(ix*48,ix*48+len(z))
            ref=frozen.get(a-4) if a in (4,5)and j>=14 else None
            cache=Patch(None if ref is None else tuple(m[sl]for m in ref),p)
            mask=forbid if j>=14 and a in (2,3)else causal
            z.copy_(b(z,position_embeddings=s.rot,past_key_values=cache,attention_mask=mask[None,None],use_cache=False))
            if ref is not None:
                # The altered edge is only for queries strictly after p. Preserve the source trajectory.
                z[:,:q]=u[1 if a==4 else 0,sl,:q]
            if a<2:target.append(tuple(h[:,:,p].contiguous()for h in cache.full))
            if a<5:kv.append(tuple(h[::2,:,:q+1].contiguous()for h in cache.full))
        if a<2:frozen[a]=tuple(t.cat(c)for c in zip(*target))
        if a<5:
            merged=tuple(t.cat(c)for c in zip(*kv))
            if a==4 and j>=14:
                assert all(t.equal(v[:,:,p],z[::2])for v,z in zip(merged,frozen[0]))
            ii=gpu(free[a][1])
            mem.append(tuple(h[ii]for h in merged))
    for x,y in zip(frozen[0],frozen[1]):
        kvstats.append(cpu((x[::2]-y[::2]).square().sum(-1).sqrt()))
    checks.append([float((u[0]-u[11]).abs().max()),float((u[:,::2,:q+1]-u[:,1::2,:q+1]).abs().max()),float((u[:2,:,:q]-u[2:4,:,:q]).abs().max())])
    assert max(checks[-1])<.03,checks[-1]
    return tuple(t.cat(v)for v in zip(*mem)),np.stack(kvstats)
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
    muted=gpu(np.concatenate([np.full(len(ii),a in (2,3))for a,ii in free]))
    for n in range(1,8):
        x,_=runner.inputs([[0]*(q+n)+[r[-1]]for r in resp]);x=x[:,-1:].contiguous()
        rot=tuple(v[:,-1:]for v in s.rot)
        for j in range(D):
            bank=mem.pop(j)
            if n==1 and j<8:bank=tuple(t.cat([v[gpu(ii)]for _,ii in free])for v in bank)
            assert bank[0].shape[2]==q+n
            with s.layers(j)as(b,):
                mask=t.ones(G,1,1,q+n+1,dtype=t.bool,device='cuda')
                if j>=14:mask[muted,0,0,p]=False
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
    seq=[r['ids']+z[:-1]for r in rr for z in r['defs']]+[r['cc']for r in rr]
    tails=[z for r in rr for z in r['defs']]
    ids=gpu([u+[0]*(L-len(u))for u in tails]);mask=ar(L)[None,:]<gpu([len(z)for z in tails])[:,None]
    x,_=runner.inputs(seq);assert s.W==q+L
    baseline=[];banks={};points=[0,1,4,8,14,20,D-3,D];checks=[];kv=[];dist=[]
    for j in range(D+1):
        if j in points:
            h=t.cat([x[:2*N:2],x[2*N:]]) if j<=8 else t.cat([u[0,::2],x])
            np.save(s.out/f'h{j}.npy',cpu(h[:,[q-5,p,q]]))
            del h
        if j==8:
            ref=x[:2*N].clone();u=edits(x,p);x=x[2*N:].clone()
        if j>=8:dist.append(cpu((u[:,::2,p:q+1]-u[0,::2,p:q+1]).square().mean(-1).sqrt()))
        if j==D:break
        with s.layers(j)as(b,):
            if j<8:
                allkv=step(b,x,s.rot,q+1);banks[j]=tuple(v[:2*N:2].contiguous()for v in allkv);del allkv
            else:
                step(b,x,s.rot)
                step(b,ref,s.rot)
                banks[j],stats=runblock(b,u,j,p,checks);kv.append(stats)
                baseline.append(float((ref-u[0]).abs().max()))
                assert baseline[-1]<.03,baseline[-1]
        s.log('B'+str(j),int(46*(j+1)/D))
    np.savez(s.out/'trace.npz',kv=np.stack(kv),rms=np.stack(dist))
    write(s.out/'audit.json',dict(points=points,checks=checks,baseline=baseline,peak=max(max(baseline),float(np.max(checks)))))
    first=output(u,ids,mask,q)
    del u,x
    t.cuda.empty_cache();s.log('full phrases',48)
    decode(first,banks,p,D)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4760);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4760,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
