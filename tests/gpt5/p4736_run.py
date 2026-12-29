"""P4736, single-unit forecasts, projection rescue and downstream path interventions."""
from p4736_predict import *
from p4735_run import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,Cache,save,features,full,F,readrows,capture,seal,route
import p4735_run as router
router.edges=router.edges[:12]+['axis','perp','rand','whole','minusAxis']
edges=router.edges
def predict(fs):
    states={k:cpu(h) for k,h in fs.items()}
    f,meta=fit(s.tag,states)
    write(s.out/'meta.json',meta)
    save('forecast',**f,**{'hs'+str(k):h for k,h in states.items()});seal('forecast')
    return f,meta
def arms(state,z,w,pred,scale):
    f,m=pred
    j=m['unit'];col=w[:,j]
    h=state[0]-z[0,:,j,None]*col
    y=dict(zip(edges,state))
    y['zero']=h
    v=f['p14'];n=len(v);ix=np.where(np.arange(n)<960,(np.arange(n)+3)%960,np.arange(n))
    J=v[:,2:13];Y=v[:,13:24];Z=v[:,0]
    for k,a in dict(avg=f['mean'][0],emb=f['p0'][:,0],hs8=f['p8'][:,0],z14=Z,
            joint=dose(Z,J,Y,m),wrongJ=dose(Z,J[ix],Y,m),
            fixedJ=dose(Z,f['mean'][2:13],Y,m),wrongZ=Z[ix],reverse=-Z).items():
        y[k]=h+t.as_tensor(a,device=h.device,dtype=h.dtype).expand(n)[:,None]*col
    y['true']=h+z[0,:,j,None]*col
    for k in [-.25,.25,-1,1]:y['x'+str(k)]=h+(k*scale/col.norm())*col
    return list(y),t.stack(list(y.values()))
def split_block(b,kv,p,a):
    # Zero-dose reference first. GLM packed gate and up rows.
    out=[]
    for mode in ['mlp','att','gate','up']:
        x=a.clone()
        def clamp(mod,args,y):
            g,u=y.chunk(2,-1)
            n=len(g)//5
            return t.cat([g[:n].repeat(5,1,1) if mode=='gate'else g,
                          u[:n].repeat(5,1,1) if mode=='up'else u],-1)
        hk=b.mlp.gate_up_proj.register_forward_hook(clamp)if mode in ['gate','up'] else None
        try:step(b,kv,x,p,mode)
        finally:
            if hk:hk.remove()
        out.append(x)
    return t.stack(out)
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
            pred=predict(fs);state=x[j,p][None].expand(len(edges),-1,-1).clone()
            s.log('forecast sealed',25)
        with s.layers(k)as(b,):
            init=x[j,p];a,head,mem=capture(b,x,p,k,dirs,heads)
            H.append(head)
            if k!=at:M.append((x[j,p]-init-a)@dirs.T)
            if k>=14:
                before=state
                state,ao,z=route(b,mem,p,before,chosen[k],span,heads,k,at,idx)
                if k==at-2:
                    # One causal intervention after B32/B24, preceding and later NR propagated.
                    v=F.normalize(dirs[3+pred[1]['unit']],dim=0)
                    dx=state[0]-state[1];alpha=dx@v;ax=alpha[:,None]*v
                    rnd=t.randn_like(dx);rnd=F.normalize(rnd-(rnd@v)[:,None]*v,dim=1)*alpha.abs()[:,None]
                    audit['beforeAxis']=float((state[12:]-state[1]).abs().max())
                    audit['norm']=float((ax.norm(dim=1)-rnd.norm(dim=1)).abs().max())
                    state[12:]=state[1]+t.stack([ax,dx-ax,rnd,dx,-ax])
                    save('project',alpha=alpha,norm=dx.norm(dim=-1),axis=v)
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
            if s.tag=='glm' and k==D-2:
                variants=split_block(b,kv,p,t.cat([y[labels.index('zero')][None],y[-4:]]))
            if s.tag=='glm' and k==D-1:
                for v in variants:step(b,kv,v,p)
                aux=t.stack([last_score(v)for v in variants])
                save('split',logits=aux)
            for chunk in y.split(5):step(b,kv,chunk,p)
            del kv,chunk
        t.cuda.empty_cache()
        s.log('suffix B'+str(k),64+6*(k-at))
    if s.tag=='glm':
        audit['zero']=float(abs(aux[:,0]-last_score(y[labels.index('zero')][None])).max())
    audit['clean']=float(abs(last_score(y[0])-last_score(x[j,p])).max())
    audit['roundtrip']=float(abs(last_score(y[0])-last_score(y[labels.index('true')])).max())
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
        s.out.mkdir();t.manual_seed(4736);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4736,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
