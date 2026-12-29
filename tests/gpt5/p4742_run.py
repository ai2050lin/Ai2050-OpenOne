"""P4742. Direction and margin formation, target and downstream branch separation."""
from p4740_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal,products
from p4742_panel import *
def forecast(doc,fs):
    src=old41/s.tag
    ix=np.array(doc['train'])
    with np.load(src/'early.npz')as e:
        y=center(np.load(src/'scores.npz')['logits'][read(src/'arms.json').index('D'),128+ix].astype(float))
        out={'train':y}
        for k,x in fs.items():
            X=e['hs'+str(k)][:,ix].astype(float)
            out['p'+str(k)]=np.concatenate([krr(X,y,q.astype(float))for q in np.array_split(x,4,axis=1)])
            out['hs'+str(k)]=x
        save('early',**out);seal('early')
def branch(b,kv,v,p,key):
    if key=='both':
        step(b,kv,v,p,'mlp')
        return
    def freeze(y):
        z=y.reshape(3,-1,y.shape[-1])
        return z[:1].expand_as(z).reshape_as(y)
    def hook(m,args,y):
        if not fused:return freeze(y)
        a,u=y.chunk(2,-1)
        return t.cat([freeze(a),u] if key=='g' else [a,freeze(u)],-1)
    fused=hasattr(b.mlp,'gate_up_proj')
    proj=b.mlp.gate_up_proj if fused else (b.mlp.gate_proj if key=='g' else b.mlp.up_proj)
    h=proj.register_forward_hook(hook)
    try:step(b,kv,v,p)
    finally:h.remove()
@t.no_grad()
def run(doc):
    end=doc['model']['blocks'];at=end-6;heads=doc['model']['heads']
    prior=np.load(old41/s.tag/'map.npz');idx=gpu(prior['idx']);j=int(prior['j']);chosen=prior['chosen']
    half=float(prior['half']);d=readrows(at,prior['idx'][:3].tolist());chk={}
    rows=doc['rows'];n=len(rows)
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(n);fs={};track={};lenses=[];path=[]
    def diff(w):return (w-w[ii^4])*.5
    def snap(w,k):
        lenses.append(last_score(w))
        if k in (14,20,at,at+1):track['h'+str(k)]=cpu(w)
    span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
    for k in range(at+1):
        if k in (0,8,14):
            fs[k]=cpu(features(x,p,rows))
            snap(x[ii,p],k)
        if k==14:
            forecast(doc,fs);fs.clear()
            s.log('predictions sealed',26)
            A=x[ii,p];h=t.stack([A,A])
        with s.layers(k)as(b,):
            _,_,mem=capture(b,x,p,k,d,heads)
            if k>=14:
                prev=h
                h,ao,z=masked(b,mem,p,prev,span,int(chosen[k,0]),heads,idx)
                del mem
                snap(h[0],k+1)
                w=prev[0]+ao[0]
                rms=(w.square().mean(-1)+s.net.config.rms_norm_eps).sqrt()
                path.append(t.cat([prev[0]@d.T,ao[0]@d.T,(h[0]-w)@d.T,rms[:,None]],1))
                if k==at-2:h=t.cat([h,h[:1]])
                if k==at:
                    gu=products(prev,ao,d,j);zz=z[:,:,j]
                    col=b.mlp.down_proj.weight[:,idx[j]]
                    N=h[0]
                    chk['native']=float(abs(N-x[ii,p]).max())
                    chk['product']=float(abs(gu.prod(-1)-zz).max())
                    D=h[2]+(zz[1]-zz[2])[:,None]*col
                    u=half*col
                    save('map',gu=gu,z=zz,pos=p,chosen=chosen,idx=idx,j=j,half=half,col=col,D=D,path=t.stack(path),axes=d,**track)
                    base={'nat':N,'NR':h[1],'J':h[2],'true':D+(zz[2]-zz[1])[:,None]*col,
                          'D':D,'plus':D+u,'minus':D-u}
                    g,v=gu[0].T;gc=g-diff(g);vc=v-diff(v)
                    for name,q in [('gate',gc*v),('up',g*vc),('both',gc*vc)]:
                        base[name]=N+(q-zz[0])[:,None]*col
                    E=diff(A);L=diff(N-A)
                    base.update(dropEarly=N-E,dropLate=N-L,mid=N-diff(N),restore=N-L+L)
                    for key,op in [('alias',2),('frame',1)]:
                        r=F.normalize(L[ii^op],dim=1)*L.norm(dim=1,keepdim=True)
                        chk[key]=float((r.norm(dim=1)-L.norm(dim=1)).abs().max())
                        base[key]=N-L+r;base[key+'Wrong']=N-L-r
                    labels=list(base);y=t.stack(list(base.values()))
                    arms={key:y[4:7].clone()for key in ['g','u','both']}
                    del base,h,prev,A,N,E,L,r
        s.log('B'+str(k),int(60*(k+1)/(at+1)))
    assert max(chk.values())<.01,chk
    for k in range(at+1,end):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,ii>=0,True)
            for key,v in arms.items():branch(b,kv,v,p,key)
            for chunk in y.split(4):step(b,kv,chunk,p)
            del kv
            snap(y[0],k+1)
        s.log('suffix B'+str(k),60+6*(k-at))
    ll=last_score(y)
    chk['natural']=float(abs(ll[0]-last_score(x[ii,p])).max())
    chk['true']=float(abs(ll[2]-ll[3]).max())
    chk['restore']=float(abs(ll[0]-ll[labels.index('restore')]).max())
    for key,v in arms.items():chk['zero'+key]=float(abs(last_score(v)[0]-ll[4]).max())
    assert max(chk.values())<.01,chk
    save('suffix',lens=t.stack(lenses),**{k:last_score(v)for k,v in arms.items()})
    write(s.out/'arms.json',labels);write(s.out/'audit.json',chk)
    del arms,x
    t.cuda.empty_cache();full(y);s.log('scored',98)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4742);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4742,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
