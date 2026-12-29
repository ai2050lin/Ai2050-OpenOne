from pathlib import Path
"""Conditional natural unit discovery, held-out predictions before B14, then original causal replay."""
from p4730_run import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step
from p4667_run import Cache
from p4732_panel import *
import torch.nn.functional as F
def save(name,**kw):
    np.savez(s.out/(name+'.npz'),**{k:cpu(v) if isinstance(v,t.Tensor) else v for k,v in kw.items()})
def seal(name):
    write(s.out/(name+'.json'),dict(when=time.strftime('%F %T'),sha=sha(s.out/(name+'.npz'))))
def features(x,p,rows):
    def pool(key):
        mask=gpu([[j in r[key]for j in range(s.W)]for r in rows]).float()
        return ((mask/mask.sum(-1,keepdim=True))[:,None]@x).squeeze(1)
    return t.stack([pool('N'),pool('R'),x[ar(len(p)),p]])
def unpack(b,h):
    u=b.post_attention_layernorm(h)
    if hasattr(b.mlp,'gate_up_proj'):
        g,v=b.mlp.gate_up_proj(u).chunk(2,-1)
        return F.silu(g),v
    g=b.mlp.gate_proj(u)
    return F.silu(g),b.mlp.up_proj(u)
def learn(b,g,u):
    z=g*u;w=b.mlp.down_proj.weight
    # data-independent colour readout columns, scale before terminal norm
    proj=(s.head*s.net.model.norm.weight)@w
    proj-=proj.mean(0)
    # Remove frame + part average to avoid searching by template alone
    c=z.reshape(-1,8,z.shape[-1]);c=(c-c.mean(0)).flatten(0,1)
    std=c.square().mean(0).sqrt()
    val=std*proj.square().mean(0).sqrt()
    seed=int(val.argmax())
    # per-unit signed association network on the most variable colour contributors
    pool=val.topk(512).indices
    X=F.normalize(c[:,pool],dim=0)
    C=X.T@X
    central=(C.abs().topk(9).values[:,1:]**2).mean(1).sqrt()
    ix=pool[(val[pool]*(.25+central)).argsort(descending=True)[:128]]
    rms=z.square().mean(0).sqrt()*w.norm(dim=0)
    r=cpu(rms);ban=set(cpu(ix).tolist());active=[]
    for j in cpu(ix[:32]):
        a=next(int(v) for v in np.argsort(abs(r-r[j])) if v not in ban)
        active.append(a);ban.add(a)
    control=np.random.default_rng(4732).choice([i for i in range(len(r))if i not in ban],32,replace=False)
    # rank-32 PC plane of the centred product, intervened via down_proj
    eig,U=t.linalg.eigh(c@c.T)
    pc=F.normalize(U[:,-32:].T@c,dim=1)
    anchor=9998 if s.tag=='qwen' else seed
    save('discover',ix=ix,active=active,control=control,rms=rms,score=val,pool=pool,corr=C,anchor=anchor,
         projection=proj[:,ix],pc=pc,trainZ=z,trainG=g[:,ix],trainU=u[:,ix])
    seal('discover')
    return ix,gpu(active),gpu(control),pc,anchor
def fit(f,x,train,rows):
    g,u=train
    z=g*u
    means=z.mean(0)
    pred={'mean':means.expand(len(rows),-1)}
    for k in (0,8,14):
        Y=t.cat([f[k],x[k]],dim=1).double()
        d=F.normalize(Y-Y[:,:len(z)].mean(1,keepdim=True),dim=2)
        a,b,c=d@d.transpose(-1,-2)
        K=(a+b+c+a*b)/4
        n=len(z)
        weights=t.linalg.solve(K[:n,:n]+.5*t.eye(n,device='cuda'),K[:n,n:]).T.float()
        def transform(y):return y.mean(0)+weights@(y-y.mean(0))
        pred['h'+str(k)]=transform(z)
        if k==14:
            pred['G']=transform(g);pred['U']=transform(u)
            pred['product']=pred['G']*pred['U']
    save('forecast',**pred,**{'hs'+str(k):v for k,v in x.items()})
    seal('forecast')
    return pred
def init_cache(rows,p):
    def mask(key):
        return gpu([[i in r[key]for i in range(s.W)]for r in rows])
    n,r=mask('N'),mask('R')
    bg=gpu([[j in range(v['N'][0]-len(v['R']),v['N'][0])for j in range(s.W)]for v in rows])
    assert not (bg&(n|r)).any() and t.equal(bg.sum(-1),r.sum(-1))
    return n,r,bg
routes=['intact','partV','part','name','both','background','early','late']
def advance(b,mem,states,p,masks,k,at,collect=False):
    n,r,bg=masks;none=r&False
    # block only terminal-query edges, preserving all other positions
    exclude=t.stack([none,none,r,n,n|r,bg,r if k<(14+at)//2 else none,r if k>=(14+at)//2 else none])
    outs=[];gates=[];ups=[]
    for j in range(0,len(p),48):
        ids=ar(min(48,len(p)-j))+j
        sel=ids.repeat(len(routes));pos=p[sel]
        h=states[:,ids].reshape(-1,1,s.H)
        a=exclude[:,ids].flatten(0,1)
        m=((ar(s.W)<=pos[:,None])&~a)[:,None,None]
        class Edge(Cache):
            def update(self,*args,**kw):
                key,v=super().update(*args,**kw)
                v[len(ids):2*len(ids)].masked_fill_(r[ids,None,:,None],0)
                return key,v
        rot=tuple(a[0,pos][:,None]for a in s.rot)
        hook=None
        if collect:
            def capture(mod,args):
                v=args[0][:,0]
                g,v=b.mlp.gate_up_proj(v).chunk(2,-1)
                gates.append(F.silu(g).view(len(routes),len(ids),-1))
                ups.append(v.view(len(routes),len(ids),-1))
            hook=b.mlp.register_forward_pre_hook(capture)
        try:y=b(h,position_embeddings=rot,past_key_values=Edge(mem,sel,pos),attention_mask=m,use_cache=False)
        finally:
            if hook:hook.remove()
        outs.append(y.view(len(routes),len(ids),-1))
    return t.cat(outs,1),t.cat(gates,1)if collect else None,t.cat(ups,1)if collect else None
def arms(b,h,g,u,groups,pred,nfood):
    ix,act,rand,pc,anchor=groups
    w=b.mlp.down_proj.weight
    z=g*u
    def wr(v,i):return v@w[:,i].T
    def delta(i):return wr(z[0][:,i],i)
    i=ix[:32];dn=delta(i);norm=dn.norm(dim=-1,keepdim=True)
    a={'natural':h[0]}
    for j in [1,8,32,128]:a['off'+str(j)]=h[0]-delta(ix[:j])
    a['anchor']=h[0]-delta([anchor])
    a['active']=h[0]-delta(act)
    a['random']=h[0]-delta(rand)
    # compare perturbations at the smaller of the two norms
    for label,d in [('activity',delta(act)),('rand',delta(rand)),('pc',(z[0]@pc.T)@(pc@w.T))]:
        mag=d.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        amp=t.minimum(norm,mag)
        a['cut_'+label]=h[0]-dn*(amp/norm.clamp_min(1e-12))
        a['ctrl_'+label]=h[0]-d*(amp/mag)
    a['zero']=h[0]-z[0]@w.T
    a['only']=a['zero']+dn
    a['onlyActive']=a['zero']+delta(act)
    for key in ('mean','h0','h8','h14','product'):
        a['fill_'+key]=a['off32']+wr(pred[key][:,:32],i)
    a['true']=a['off32']+dn
    pair=ar(len(h[0]));pair[:nfood]^=1
    for name,sel in [('anchor',[anchor]),('group',i)]:
        G,U=g[0][:,sel],u[0][:,sel]
        for j,v in [('G',G[pair]*U),('U',G*U[pair]),('GU',(G*U)[pair])]:
            a[name+j]=h[0]+wr(v-G*U,sel)
    for j,name in enumerate(routes[1:],1):
        a[name]=h[j]
        a[name+'True']=h[j]+wr(z[0][:,i]-z[j][:,i],i)
        a[name+'Active']=h[j]+wr(z[0][:,act]-z[j][:,act],act)
        if name in ('part','name','both'):
            for key in ('mean','h14'):
                a[name+key]=h[j]+wr(pred[key][:,:32]-z[j][:,i],i)
            a[name+'Off']=h[j]-wr(z[j][:,i],i)
    write(s.out/'arms.json',list(a))
    save('units',g=g[:,:,ix],u=u[:,:,ix],ag=g[:,:,anchor],au=u[:,:,anchor],write=norm,
         active=delta(act).norm(dim=-1),anchorW=w[:,anchor],columns=w[:,i],z=z[0])
    return t.stack(list(a.values()))
def full(y):
    head=s.load('lm_head.weight')
    out=[];tops=[];vals=[];kls=[]
    for j in range(0,y.shape[1],12):
        h=s.net.model.norm(y[:,j:j+12])
        lp=F.log_softmax(h[0]@head.T,-1)
        for f,l in enumerate(h.split(6)):
            raw=l@head.T
            p=raw.log_softmax(-1)
            val,top=raw.topk(2)
            if not f:topj=[];valj=[];klj=[];colj=[]
            topj.append(cpu(top));valj.append(cpu(val));klj.append(cpu(((lp-p)*lp.exp()).sum(-1)))
            colj.append(cpu(raw[:,:,[c[0]for c in s.cols]]))
        out.append(np.concatenate(colj));tops.append(np.concatenate(topj));vals.append(np.concatenate(valj));kls.append(np.concatenate(klj))
    save('scores',logits=np.concatenate(out,1),tokens=np.concatenate(tops,1),values=np.concatenate(vals,1),kl=np.concatenate(kls,1))
@t.no_grad()
def run(doc):
    rows=doc['rows'];train=[r for r in rows if r['split']=='train'];rows=rows[len(train):]
    D=doc['model']['blocks'];at=D-6
    assert len(train)==256
    f={};features2={}
    for stage,rr in enumerate([train,rows]):
        x,p=runner.inputs([r['ids']for r in rr]);j=ar(len(rr))
        masks=init_cache(rr,p)
        for k in range(at+1):
            if k in (0,8,14):
                (features2 if stage else f)[k]=features(x,p,rr)
            if stage and k==14:
                pred=fit(f,features2,target,rows)
                h=x[j,p].unsqueeze(0).expand(len(routes),-1,-1).clone()
                s.log('predictions sealed',48)
            with s.layers(k)as(b,):
                if not stage or k<14:
                    if k==at:
                        before=x[j,p]
                        z,a,_=natural(b,x,p,j>=0,False)
                        g,u=unpack(b,before+a)
                        assert (g*u-z).abs().max()<.002
                        groups=learn(b,g,u);target=(g[:,groups[0]],u[:,groups[0]])
                        save('train',**{'hs'+str(q):v for q,v in f.items()})
                    else:
                        for v in x.split(32):v.copy_(b(v,position_embeddings=s.rot,use_cache=False))
                else:
                    z,a,mem=natural(b,x,p,j>=0,True)
                    h,G,U=advance(b,mem,h,p,masks,k,at,k==at)
                    if k==at:
                        audit={'replay':float((h[0]-x[j,p]).abs().max()),'z':float((G[0]*U[0]-z).abs().max())}
                        y=arms(b,h,G,U,groups,pred,len(rows)-80)
                        steps=[cpu(last_score(y))]
                s.log(('holdout'if stage else'train')+' B'+str(k),1+int(34*(k+1)/(at+1)) if not stage else 35+int(37*(k+1)/(at+1)))
    for k in range(at+1,D):
        with s.layers(k)as(b,):
            z,a,mem=natural(b,x,p,j>=0,True)
            # exact residual telescope through attention, then MLP; one saved direction per arm
            mid=[]
            def trace(m,args,v):mid.append(v[:,0].reshape(-1,sz,s.H))
            for i in range(0,len(y),6):
                v=y[i:i+6];oldh=v.clone()
                hook=b.self_attn.o_proj.register_forward_hook(trace)
                try:
                    for lo in range(0,len(p),48):
                        sz=min(48,len(p)-lo)
                        idx=slice(lo,lo+sz)
                        step(b,tuple(z0[idx]for z0 in mem),v[:,idx],p[idx])
                finally:hook.remove()
                steps_mid=cpu(last_score(oldh+t.cat(mid,1)))
                if not i:mids=[]
                mids.append(steps_mid);mid=[]
            steps.extend([np.concatenate(mids),cpu(last_score(y))])
            s.log('suffix B'+str(k),72+4*(k-at))
    audit['score']=float(abs(last_score(x[j,p])-last_score(y[0])).max())
    audit['true']=float(abs(last_score(y[0])-last_score(y[read(s.out/'arms.json').index('true')])).max())
    write(s.out/'audit.json',audit)
    assert max(audit.values())<.01,audit
    save('path',logits=np.stack(steps))
    del mem,x
    full(y)
def main(tag):
    check_write(R,10<<30)

    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert s.tag=='glm' and not(s.out/'plan.json').exists() and sha(Path(__file__))==read(R/'retry.json')['sha']
        t.manual_seed(4732);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4732,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    if sys.argv[1]=='serial':run_serial(__file__)
    else:main(sys.argv[1])
