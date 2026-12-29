"""Receiver-conditioned signed writes, upstream factorial and pre-B14 delta rescue."""
from p4734_panel import *
from p4733_stream import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,Cache,save,features,full,F,readrows
from p4732_run import seal
edges=['natural','N','R','NR','ctrl','bg','freezeMLP','freezeSelected']
def predict(test):
    d=old33/s.tag
    u=np.load(d/'routes.npz');f=np.load(d/'forecast.npz')
    z=gpu(u['prod'][0,:1056]);dv=z-gpu(u['prod'][3,:1056])
    gu=gpu(u['gu'][0,:1056])
    y=t.cat([z,dv,gu],-1).double()
    base=y.mean(0)
    out={'mean':base[None].expand(test[0].shape[1],-1).float()}
    for k in [0,8,14]:
        x=gpu(f['hs'+str(k)][:,:1056]).double()
        mu=x.mean(1,keepdim=True)
        b=F.normalize(x-mu,dim=-1)
        def gram(h):
            a,r,l=F.normalize(h-mu,dim=-1)@b.transpose(1,2)
            return (a+r+l+a*r)/4
        weights=t.linalg.solve(gram(x)+.5*t.eye(len(y),device='cuda'),y-base)
        out[str(k)]=(base+gram(test[k].double())@weights).float()
    save('forecast',**out,**{'hs'+str(k):v for k,v in test.items()})
    seal('forecast')
    return out
def capture(b,x,p,k,dirs,nheads):
    out=[];kys=[];vas=[];att=[]
    for j in range(0,len(p),32):
        v=x[j:j+32];r=p[j:j+len(v)];ix=ar(len(v));c=Cache()
        hooks=[b.self_attn.o_proj.register_forward_pre_hook(lambda m,a:out.append(a[0][ix,r])),
               b.self_attn.o_proj.register_forward_hook(lambda m,a,y:att.append(y[ix,r]))]
        try:v.copy_(b(v,position_embeddings=s.rot,past_key_values=c if k>=14 else None,use_cache=False))
        finally:
            for hk in hooks:hk.remove()
        if k>=14:kys.append(c.full[0]);vas.append(c.full[1])
    q=t.cat(out).view(len(p),nheads,-1)
    proj=(dirs@b.self_attn.o_proj.weight).view(6,nheads,-1)
    return t.cat(att),t.einsum('bhi,chi->bhc',q,proj),(t.cat(kys),t.cat(vas))if k>=14 else None
def replay(b,kv,p,h,sel,spans,heads,last,idx):
    N,role,bg=spans;res=[];att=[];zs=[];e=len(edges)
    for ix in ar(len(p)).split(32):
        n=len(ix);pos=p[ix].repeat(e);ids=ix.repeat(e)
        mask=(ar(s.W)<=pos[:,None])[:,None,:].expand(-1,heads,-1).clone().view(e,n,heads,s.W)
        a,c=sel
        for j,(head,m)in enumerate([(a,N),(a,role),(a,N|role),(c,N|role),(a,bg),(a,N|role),(a,N|role)],1):
            mask[j,:,head]&=~m[ix]
        # freezeSelected restores the selected head's natural output BEFORE O. 
        def freeze(mod,inp):
            q=inp[0].view(e,n,heads,-1).clone()
            q[7,:,a]=q[0,:,a]
            return (q.view_as(inp[0]),)
        def lock(mod,inp,out):
            if not last:
                out=out.clone()
                out[6*n:7*n]=out[:n]
            return out
        hooks=[b.self_attn.o_proj.register_forward_pre_hook(freeze),
               b.self_attn.o_proj.register_forward_hook(lambda m,x,y:att.append(y[:,0].view(e,n,-1))),
               b.mlp.register_forward_hook(lock)]
        if last:hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,x:zs.append(x[0][:,0].view(e,n,-1)[:,:,idx])))
        try:
            y=b(h[:,ix].reshape(-1,1,s.H),position_embeddings=tuple(q[0,pos][:,None]for q in s.rot),
                attention_mask=mask.reshape(-1,heads,1,s.W),past_key_values=Cache(kv,ids,pos),use_cache=False)
        finally:
            for hook in hooks:hook.remove()
        res.append(y.view(e,n,-1))
    return t.cat(res,1),t.cat(att,1),t.cat(zs,1)if last else None
def tests(h,z,gu,w,pred,scale):
    A=dict(zip(edges,h))
    for j in range(3):
        col=w[:,j];amp=scale/col.norm()
        for side,i in [('clean',0),('hurt',3)]:
            zero=h[i]-z[i,:,j,None]*col
            name=f'{side}{j}'
            A[name+'zero']=zero
            for g,dose in [('low',.25),('high',1.)]:
                for sign,sg in [('p',1),('m',-1)]:
                    A[name+g+sign]=zero+sg*dose*amp*col
    def write(delta):return delta@w[:,:delta.shape[1]].T
    def rescue(lab,d):A[lab]=h[3]+write(d)
    G=F.silu(gu[:,:,:3]);U=gu[:,:,3:]
    rescue('true3',z[0,:,:3]-z[3,:,:3]);rescue('true32',z[0]-z[3])
    rescue('gate',(G[0]-G[3])*U[3]);rescue('up',G[3]*(U[0]-U[3]))
    rescue('joint',G[0]*U[0]-G[3]*U[3])
    for key,p in pred.items():
        rescue('delta'+key,p[:,32:64])
        rescue('fill'+key,p[:,:32]-z[3])
    rescue('opposite',-pred['14'][:,32:64])
    A['roundtrip']=A['clean0zero']+z[0,:,0,None]*w[:,0]
    return list(A),t.stack(list(A.values()))
@t.no_grad()
def run(doc):
    rr=doc['rows'];D=doc['model']['blocks'];at=D-6
    u=np.load(old33/s.tag/'routes.npz')
    idx=gpu(u['ix']);heads=doc['model']['heads'];chosen=u['chosen']
    assert cpu(idx[:3]).tolist()==doc['units']
    dirs=readrows(at,doc['units'])
    x,p=runner.inputs([r['ids']for r in rr]);j=ar(len(p))
    def mask(key):return gpu([[i in r[key]for i in range(s.W)]for r in rr])
    N,role=mask('N'),mask('R')
    bg=gpu([[i in range(r['N'][0]-len(r['R']),r['N'][0])for i in range(s.W)]for r in rr])
    assert t.equal(bg.sum(1),role.sum(1))and not (bg&(N|role)).any()
    fs={};H=[];M=[];T=[];audit={}
    emb=x[j,p]@dirs.T
    for k in range(at+1):
        if k in [0,8,14]:fs[k]=features(x,p,rr)
        if k==14:
            pred=predict(fs)
            state=x[j,p][None].expand(len(edges),-1,-1).clone()
            s.log('predictions sealed',25)
        with s.layers(k)as(b,):
            init=x[j,p];a,head,mem=capture(b,x,p,k,dirs,heads)
            H.append(head)
            if k!=at:M.append((x[j,p]-init-a)@dirs.T)
            if k>=14:
                before=state
                state,ao,z=replay(b,mem,p,before,chosen[k],(N,role,bg),heads,k==at,idx)
                T.append(t.stack([ao@dirs.T,(state-before-ao)@dirs.T if k!=at else t.zeros_like(ao@dirs.T)]))
                del mem
                if k==at:
                    audit['intact']=float((state[0]-x[j,p]).abs().max())
                    audit['freezeSelected']=float(abs(state[7]-state[0]).max())
                    un=before+ao
                    rms=(un.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
                    gu=(un@dirs.T)/rms
                    hh=t.stack(H);mm=t.stack(M);tt=t.stack(T)
                    base=emb+hh[:14].sum((0,2))+mm[:14].sum(0)
                    audit['rebuild']=float(abs((base+tt.sum((0,1)))/rms-gu).max())
                    audit['prod']=float(abs(F.silu(gu[:,:,:3])*gu[:,:,3:]-z[:,:,:3]).max())
                    w=b.mlp.down_proj.weight[:,idx]
                    scale=(gpu(u['prod'][0,:1056,:3]).square().mean(0).sqrt()*w[:,:3].norm(dim=0)).median()
                    save('map',H=hh,M=mm,emb=emb,T=tt,rms=rms,gu=gu,z=z,chosen=chosen,ix=idx,scale=scale,W=w,edges=np.array(edges),pos=p)
                    labels,y=tests(state,z,gu,w,pred,scale)
                    write(s.out/'arms.json',labels)
                    del hh,mm,tt,un,ao,before,state
        s.log('upstream B'+str(k),int(64*(k+1)/(at+1)))
    t.cuda.empty_cache();lens=[]
    for k in range(at+1,D):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,j>=0,True)
            for chunk in y.split(5):step(b,kv,chunk,p)
            lens.append(last_score(y))
            del kv,chunk
        t.cuda.empty_cache()
        s.log('downstream B'+str(k),64+5*(k-at))
    audit['clean']=float(abs(last_score(y[0])-last_score(x[j,p])).max())
    audit['roundtrip']=float(abs(last_score(y[0])-last_score(y[-1])).max())
    audit['joint']=float(abs(last_score(y[labels.index('joint')])-last_score(y[labels.index('true3')])).max())
    save('lens',score=t.stack(lens))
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
        s.out.mkdir();t.manual_seed(4734);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4734,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
