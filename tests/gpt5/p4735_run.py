"""Local P4735. Clamp pre-target selected heads and MLP, suffix six-factor replay."""
from p4735_panel import *
from p4734_run import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,Cache,save,features,full,F,readrows,capture,seal
edges=['natural','NR','ctrl','head','mlp','both','early','late','m29','m30','m31','m32']
def predict(fs,n):
    d=old34/s.tag
    z0=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    # targets indexed [object,frame,unit]; reference means solely on the old 154
    z=gpu(z0['z'][:,740:1048]).double()
    gu=gpu(z0['gu'][0,740:1048,3:]).double()
    y=t.cat([z[0]-z[3],gu],1).reshape(154,2,-1)
    c=y.mean(0);res=(y-c).flatten(0,1)
    p=(ar(n)%4)//2;q=ar(n)%2
    common=(c[p]+c[q])/2
    out={'C':common.float()}
    for k in [0,8,14]:
        x=gpu(f['hs'+str(k)][:,740:1048]).double()
        mu=x.mean(1,keepdim=True)
        b=F.normalize(x-mu,dim=-1)
        def gram(h):
            a,r,l=F.normalize(h-mu,dim=-1)@b.transpose(1,2)
            return (a+r+l+a*r)/4
        K=gram(x);K=K+.5*t.eye(len(res),device='cuda')
        v=gram(fs[k].double())
        out['D'+str(k)]=(v@t.linalg.solve(K,res)).float()
        if k==14:
            yy=y.flatten(0,1);out['plain']=(yy.mean(0)+v@t.linalg.solve(K,yy-yy.mean(0))).float()
    save('forecast',**out,**{'hs'+str(k):v for k,v in fs.items()});seal('forecast')
    return out
def route(b,kv,p,h,sel,span,heads,k,at,idx):
    res=[];att=[];zs=[];e=len(edges);a,c=sel
    w=k-(at-5)
    for ix in ar(len(p)).split(32):
        n=len(ix);pos=p[ix].repeat(e);ids=ix.repeat(e)
        mask=(ar(s.W)<=pos[:,None])[:,None,:].expand(-1,heads,-1).clone().view(e,n,heads,s.W)
        mask[1:,:,a]&=~span[ix]
        mask[2,:,a]=mask[0,:,a];mask[2,:,c]&=~span[ix]
        def freeze(mod,inp):
            v=inp[0].view(e,n,heads,-1).clone()
            if 0<=w<=3:
                for i in (3,5):v[i,:,a]=v[0,:,a]
            return (v.view_as(inp[0]),)
        def lock(mod,inp,out):
            if 0<=w<=3:
                out=out.clone()
                for i in (4,5,6 if w<2 else 7,8+w):out[i*n:(i+1)*n]=out[:n]
            return out
        hooks=[b.self_attn.o_proj.register_forward_pre_hook(freeze),
               b.self_attn.o_proj.register_forward_hook(lambda m,x,y:att.append(y[:,0].view(e,n,-1))),
               b.mlp.register_forward_hook(lock)]
        if k==at:hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,x:zs.append(x[0][:,0].view(e,n,-1)[:,:,idx])))
        try:
            y=b(h[:,ix].reshape(-1,1,s.H),position_embeddings=tuple(q[0,pos][:,None]for q in s.rot),
                attention_mask=mask.reshape(-1,heads,1,s.W),past_key_values=Cache(kv,ids,pos),use_cache=False)
        finally:
            for hook in hooks:hook.remove()
        res.append(y.view(e,n,-1))
    return t.cat(res,1),t.cat(att,1),t.cat(zs,1)if k==at else None
def arms(h,z,w,pr,amp):
    d=dict(zip(edges,h))
    common=pr['C'][:,:32];n=len(common);p=ar(n)
    perm=t.where(p<1280,(p+4)%1280,1280+(p-1280+4)%48)
    def add(lab,dz):d[lab]=h[1]+dz@w.T
    add('true',z[0]-z[1]);add('common',common);add('direct',pr['plain'][:,:32])
    for k in ('0','8','14'):
        diff=pr['D'+k][:,:32];add('joint'+k,common+diff)
        if k=='14':
            add('individual',diff);add('wrong',common+diff[perm]);add('negative',common-diff)
    d['roundtrip']=h[0]-z[0]@w.T+z[0]@w.T
    j=2 if s.tag=='glm' else 0
    col=w[:,j]
    for dose in [0,-.25,.25,-1,1]:
        d['x'+str(dose)]=h[0]+(dose*amp/col.norm()-z[0,:,j,None])*col
    return list(d),t.stack(list(d.values()))
def branch(b,kv,p,v,final):
    # v[0] always follows the original zero path. Four doses per active-bit mask.
    results=[];num=(len(v)-1)//4
    for i in range(0,len(p),12):
        sel=ar(min(len(p)-i,12))+i
        ns=len(sel);h=v[:,sel]
        x=t.cat([h[:1],h[1:].repeat(4,1,1)]).reshape(-1,1,s.H)
        ids=sel.repeat(4*num*4+1);pos=p[ids]
        mask=(ar(s.W)[None]<=pos[:,None])[:,None,None]
        def lock(mod,inp,out):
            bit=1 if mod is b.self_attn.o_proj else 2
            y=out.clone()
            for m in range(4):
                if not(m&bit):
                    y[(1+m*num*4)*ns:(1+(m+1)*num*4)*ns]=y[:ns].repeat(num*4,1,1)
            return y
        hooks=[mod.register_forward_hook(lock)for mod in (b.self_attn.o_proj,b.mlp)]
        try:
            out=b(x,position_embeddings=tuple(q[0,pos][:,None]for q in s.rot),
                attention_mask=mask,past_key_values=Cache(kv,ids,pos),use_cache=False)
        finally:
            for hook in hooks:hook.remove()
        y=out[:,0].reshape(1+16*num,ns,s.H)
        results.append(last_score(y)if final else y)
    return t.cat(results,1)
@t.no_grad()
def run(doc):
    rr=doc['rows'];D=doc['model']['blocks'];at=D-6
    u=np.load(old34/s.tag/'map.npz');idx=gpu(u['ix']);heads=doc['model']['heads'];chosen=u['chosen']
    assert cpu(idx[:3]).tolist()==doc['units']
    dirs=readrows(at,doc['units'])
    x,p=runner.inputs([r['ids']for r in rr]);j=ar(len(p))
    span=gpu([[i in r['N']or i in r['R']for i in range(s.W)]for r in rr])
    fs={};H=[];M=[];T=[];audit={}
    emb=x[j,p]@dirs.T
    for k in range(at+1):
        if k in [0,8,14]:fs[k]=features(x,p,rr)
        if k==14:
            pred=predict(fs,len(rr));state=x[j,p][None].expand(len(edges),-1,-1).clone()
            s.log('forecast sealed',25)
        with s.layers(k)as(b,):
            init=x[j,p];a,head,mem=capture(b,x,p,k,dirs,heads)
            H.append(head)
            if k!=at:M.append((x[j,p]-init-a)@dirs.T)
            if k>=14:
                before=state
                state,ao,z=route(b,mem,p,before,chosen[k],span,heads,k,at,idx)
                T.append(t.stack([ao@dirs.T,(state-before-ao)@dirs.T if k!=at else t.zeros_like(ao@dirs.T)]))
                del mem
                if k==at:
                    audit['intact']=float((state[0]-x[j,p]).abs().max())
                    un=before+ao
                    rms=(un.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
                    gu=(un@dirs.T)/rms
                    hh=t.stack(H);mm=t.stack(M);tt=t.stack(T)
                    base=emb+hh[:14].sum((0,2))+mm[:14].sum(0)
                    audit['rebuild']=float(abs((base+tt.sum((0,1)))/rms-gu).max())
                    audit['prod']=float(abs(F.silu(gu[:,:,:3])*gu[:,:,3:]-z[:,:,:3]).max())
                    w=b.mlp.down_proj.weight[:,idx]
                    scale=float(u['scale'])
                    save('map',H=hh,M=mm,emb=emb,T=tt,rms=rms,gu=gu,z=z,chosen=chosen,ix=idx,scale=scale,W=w,edges=np.array(edges),pos=p)
                    labels,y=arms(state,z,w,pred,scale)
                    write(s.out/'arms.json',labels)
                    del hh,mm,tt,un,ao,before,state
        s.log('capture B'+str(k),int(64*(k+1)/(at+1)))
    t.cuda.empty_cache()
    for k in range(at+1,D):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,j>=0,True)
            if s.tag=='glm' and k>=D-3:
                if k==D-3:v=y[-5:].clone()
                v=branch(b,kv,p,v,k==D-1)
            for chunk in y.split(5):step(b,kv,chunk,p)
            del kv,chunk
        t.cuda.empty_cache()
        s.log('suffix B'+str(k),64+6*(k-at))
    if s.tag=='glm':
        ref=last_score(y[-5:])
        audit['factor']=float(abs(t.cat([v[:1],v[-4:]])-ref).max())
        save('factor',logits=v[1:].reshape(64,4,len(p),11),zero=v[0])
    audit['clean']=float(abs(last_score(y[0])-last_score(x[j,p])).max())
    audit['roundtrip']=float(abs(last_score(y[0])-last_score(y[labels.index('roundtrip')])).max())
    write(s.out/'audit.json',audit)
    assert max(audit.values())<.01,audit
    del x
    t.cuda.empty_cache()
    full(y)

def go(tag):
    check_write(R,6<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4735);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4735,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
