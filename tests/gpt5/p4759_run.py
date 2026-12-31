"""P4759. Natural full phrases, crossing and transfer of last-position four-cell interactions."""
from p4755_retry import s,t,runner,cpu,gpu,ar,platform,traceback,run_serial,Cache,Prefix,advance
from p4759_panel import *
def norm(a):return a.norm(dim=-1,keepdim=True)
def equal(a,b):return a*norm(b)/norm(a).clamp_min(1e-12)
def study(h,target):
    y=interaction(target)
    forecasts=np.stack([fit(x,y)for x in h])
    p=s.out/'pred.npz';np.savez(p,y=forecasts)
    write(s.out/'lock.json',dict(sha=sha(p),when=time.strftime('%F %T')))
    v=gpu(y[T:]);xx=gpu(target[T:])
    scene=(xx-xx[ar(N)^1])/2-v
    raw=gpu(forecasts[-1])
    sg,fg,pg=[equal(u,v)for u in raw]
    shuffled=equal(fg.roll(8,0),v)
    rnd=equal(t.randn_like(v),v)
    levels=t.stack([sg,fg,pg,shuffled,rnd])
    err=float(((norm(levels)-norm(v)).abs()/(1+norm(v))).max())
    assert err<1.e-4,err
    z=t.zeros_like(v);damage=-2*v
    # Stop-gradient, frozen replacement at hs[D-3]. Use true scale only for direction diagnostics.
    edits=t.stack([z,-v,damage,-2*scene,damage-2*scene,damage+2*sg,damage+2*fg,damage+2*pg,
                   damage+2*shuffled,damage+2*rnd,damage-2*fg,damage,damage+2*raw[0],damage+2*raw[1]])
    np.savez(s.out/'intervention.npz',delta=cpu(edits),scaleError=err)
    return edits
def step(b,x,rot,keep=None,kv=None):
    slots=[[],[]]
    for j,v in enumerate(x.split(48)):
        cache=Cache() if kv is None else Append(kv,j*48)
        m=t.ones((1,1,1,kv[0].shape[2]+1),dtype=t.bool,device='cuda')if kv is not None else None
        v.copy_(b(v,position_embeddings=rot,past_key_values=cache,attention_mask=m,use_cache=False))
        if keep is not None:
            for a,u in zip(slots,cache.full):a.append(u[:,:,:keep].contiguous())
    if keep is not None:return tuple(t.cat(a)for a in slots)
class Append:
    def __init__(self,kv,idx):self.kv=kv;self.idx=idx
    def update(self,k,v,*args,**kw):
        self.full=tuple(t.cat([a[self.idx:self.idx+len(u)],u],2)for a,u in zip(self.kv,(k,v)))
        return self.full
class Suffix:
    def __init__(self,kv,ids,q):self.kv=kv;self.ids=ids;self.q=q
    def update(self,k,v,*args,**kw):
        self.full=tuple(t.cat([a[self.ids,:,:self.q],u],2)for a,u in zip(self.kv,(k,v)))
        return self.full
def late(b,u,kv,q):
    arms,n,l,H=u.shape
    mask=(ar(q+l)[None,:]<=q+ar(l)[:,None])[None,None]
    rot=tuple(r[:,q:q+l]for r in s.rot)
    held=[]
    for a in range(arms):
        cache_list=[[],[]]
        for j,v in enumerate(u[a].split(64)):
            cache=Suffix(kv,ar(len(v))+j*64+T,q)
            v.copy_(b(v,position_embeddings=rot,past_key_values=cache,attention_mask=mask,use_cache=False))
            if a in freeArms:
                for dst,dom in zip(cache_list,cache.full):
                    dst.append(dom[::4,:,:q+1].contiguous())
        if a in freeArms:held.append(tuple(t.cat(v)[gpu(test)]for v in cache_list))
    return tuple(t.cat(z)for z in zip(*held))
def readout(u,head,ids,mask):
    # Unnormalized full sequence log likelihood including terminal period, with component LP.
    na,n,l,H=u.shape;top=[];toplog=[];lp=t.zeros((na,n,l),device='cuda')
    targets=ids.flatten()
    for a in range(na):
        z=u[a].reshape(-1,H)
        for j in t.where(mask.flatten())[0].split(256):
            w=s.net.model.norm(z[j])@head.T
            lp[a].view(-1)[j]=w.gather(1,targets[j,None])[:,0]-w.logsumexp(-1)
        val=[];idx=[]
        for chunk in u[a,::4,0].split(128):
            v,i=(s.net.model.norm(chunk)@head.T).topk(8)
            val.append(v);idx.append(i)
        top.append(t.cat(idx));toplog.append(t.cat(val))
        if a%4==0:s.log('read'+str(a),37+a)
    first=cpu(t.stack(top));np.savez(s.out/'phrases.npz',lp=cpu(lp),tokens=cpu(ids),mask=cpu(mask),first=first,logits=cpu(t.stack(toplog)))
    return first
def decode(doc,banks,q,first):
    G=len(freeArms);D=doc['model']['blocks']
    greedy=first[freeArms][:,test,0].reshape(-1,1).tolist()
    totals=9
    for i in range(1,totals):
        x,_=runner.inputs([[0]*(q+i)+[u[-1]]for u in greedy])
        x=x[:,-1:].contiguous()
        rot=tuple(r[:,-1:]for r in s.rot)
        for j in range(D):
            with s.layers(j)as(b,):
                if i==1 and j<doc['at']:
                    banks[j]=tuple(v.repeat(G,1,1,1)for v in banks[j])
                assert banks[j][0].shape[2]==q+i
                banks[j]=step(b,x,rot,q+i+1,banks[j])
            if j%16==0:s.log('free'+str(i+1)+' B'+str(j),52+int(47*(i-1+j/D)/(totals-1)))
        head=s.load('lm_head.weight')
        ids=t.cat([(s.net.model.norm(v[:,0])@head.T).argmax(-1)for v in x.split(128)])
        for row,v in zip(greedy,cpu(ids)):row.append(int(v))
        del head,x
        write(s.out/'free.json',dict(arms=freeArms,steps=i+1,tokens=greedy))
        if t.cuda.mem_get_info()[0]<3500*2**20:t.cuda.empty_cache()
@t.no_grad()
def work(doc):
    rr=doc['rows'];D=doc['model']['blocks'];at=doc['at'];L=doc['L']
    q=len(rr[0]['ids'])-1
    seq=[r['ids'] for r in rr[:T]]+[r['ids']+z[:-1] for r in rr[T:]for z in r['defs']]
    tails=[z for r in rr[T:]for z in r['defs']]
    ids=gpu([u+[0]*(L-len(u))for u in tails]);mask=ar(L)[None,:]<gpu([len(z)for z in tails])[:,None]
    x,_=runner.inputs(seq);assert s.W==q+L
    banks={};idx=gpu(np.r_[:T,T+4*np.arange(N)])
    sc=gpu([r['scene']for r in rr])
    h=[];points=sorted(set([0,4,8,14,20,D-7,at,D-1,D]))
    checks=[]
    for j in range(D+1):
        if j in points:
            state=cpu(t.stack([x[idx,sc],x[idx,sc+1],x[idx,q-2],x[idx,q]]))
            np.save(s.out/f'h{j}.npy',state)
            if j in (0,8,14):h.append(state)
            if j==at:
                edits=study(h,state[-1])
                u=x[T:,q:][None].expand(len(A),-1,-1,-1).contiguous()
                u[:,:,0]+=edits.repeat_interleave(4,1)
                u[11,:,0]-=edits[2].repeat_interleave(4,0)
                del edits
        if j==D:break
        with s.layers(j)as(b,):
            kv=step(b,x,s.rot,q+1)
            if j<at:
                banks[j]=tuple(g[T+gpu(test)*4]for g in kv)
            else:
                banks[j]=late(b,u,kv,q)
                checks.extend([float(abs(x[T:,q:]-u[0]).max()),float(abs(u[0]-u[11]).max()),
                    float(abs(u[:,:,0].view(len(A),N,4,s.H)-u[:,::4,None,0]).max())])
                assert max(checks)<.03,(j,checks)
            del kv
        if t.cuda.mem_get_info()[0]<3300*2**20:t.cuda.empty_cache()
        s.log('B'+str(j),int(36*(j+1)/D))
    del x
    t.cuda.empty_cache()
    head=s.load('lm_head.weight')
    first=readout(u,head,ids,mask)
    del head,u
    t.cuda.empty_cache()
    write(s.out/'audit.json',dict(points=points,checks=checks,peak=max(checks)))
    decode(doc,banks,q,first)
def go(tag):
    check_write(R,14<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4759);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4759,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
