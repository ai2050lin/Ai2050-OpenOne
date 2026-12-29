"""P4744 Equal response length by independent measured dose adjustment. Offline."""
from p4740_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal,products
from p4743_run import branch
from p4744_predict import *
def ctr(y):return y-y.mean(-1,keepdim=True)
def suffix(layers,x,p,N,delta,dirs):
    n=len(p);idx=ar(n)
    caches=[]
    for b in layers:
        _,_,kv=natural(b,x,p,idx>=0,True)
        caches.append(kv)
    def replay(doses):
        ys=[]
        for j in range(2):
            h=t.cat([N[None],N[None]+doses[j,:,:,None]*dirs])
            for b,kv in zip(layers,caches):
                if j:branch(b,kv,h,p,'g')
                else:step(b,kv,h,p)
            ys.append(h)
        return t.stack(ys)
    def size(z):return ctr(z[:,:, :, :]-z[:,:1]).norm(dim=-1)[:,1:]
    dose=t.ones(2,5,n,device=p.device)
    h=replay(dose)
    ll=last_score(h)
    truth=last_score(x[idx,p])
    assert (ll[0,1]-truth).abs().max()<.01
    energy=size(ll)
    assert energy.min()>1e-6
    target=.5*energy.amin((0,1))
    dl=[dose];tests=[ll]
    for k in range(3):
        dose=(dose*target[None,None,:]/energy.clamp_min(1e-7)).clamp(.00001,1.)
        hm=replay(dose);lm=last_score(hm)
        energy=size(lm);tests.append(lm);dl.append(dose)
    # Linear head intervention after final normalization. Hold the omission state fixed.
    # Split matched gated displacement into parallel and color-orthogonal components.
    v=s.net.model.norm(hm)
    base=v[0,:1];f=v[0,1:]-base;g=v[1,1:]-base
    fv=ctr(f@s.head.T);gv=ctr(g@s.head.T)
    coef=(fv*gv).sum(-1)/fv.square().sum(-1).clamp_min(1e-12)
    par=f*coef[:,:,None];orth=g-par
    ab=t.stack([(base+par)@s.head.T,(base+orth)@s.head.T,(base+par+orth)@s.head.T])
    assert (ab[2]-lm[1,1:]).abs().max()<.01
    return [cpu(z)for z in (t.cat([h.flatten(0,1),hm.flatten(0,1)]),t.stack(tests),t.stack(dl),ab,truth)]
@t.no_grad()
def run(doc):
    end=doc['model']['blocks'];cut=end-5;rows=doc['rows'];n=len(rows)
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(n);fs={}
    for k in range(cut):
        if k in (0,8,14):fs[k]=cpu(features(x,p,rows))
        if k==14:
            A=x[ii,p]
            out=predict44(s.tag,rows,fs)
            save('early',**out,**{'h'+str(i):v for i,v in fs.items()});seal('early')
            fs.clear();s.log('predictions sealed',int(54*k/cut))
        with s.layers(k)as(b,):
            for z in x.split(32):z.copy_(b(z,position_embeddings=s.rot,use_cache=False))
        s.log('B'+str(k),int(54*(k+1)/cut))
    N=x[ii,p];W=N-A;D=(W-W[ii^2])*.5
    def fit(r):return F.normalize(r,dim=-1)*D.norm(dim=1,keepdim=True)
    assert D.norm(dim=-1).min()>1e-6
    other=fit(D[ii^5])
    directions=t.stack([D,fit(D[ii^1]),fit(W[ii^5]-W[ii^3]),other,-other])
    chk={'input':float(abs(directions.norm(dim=-1)/D.norm(dim=-1)-1).max())}
    save('state',N=N,A=A,pos=p)
    before=x.cpu();drop=N-D
    del x,z,A,N,W,other; t.cuda.empty_cache()
    chunks=[]
    with s.layers(cut,5)as layers:
        for start in range(0,n,160):
            sl=slice(start,start+160)
            chunks.append(suffix(layers,before[sl].cuda(),p[sl],drop[sl],D[sl],directions[:,sl]))
            t.cuda.empty_cache()
            s.log('suffix rows '+str(min(n,start+160))+'/'+str(n),54+int(36*min(n,start+160)/n))
    del before,directions,drop,D
    t.cuda.empty_cache()
    y,l,doses,ab,truth=[np.concatenate(z,axis=k)for z,k in zip(zip(*chunks),[1,3,3,2,0])]
    del chunks
    chk.update(native=float(abs(l[0,0,1]-truth).max()),omit=float(abs(l[:,:,0]-l[0,0,0]).max()),joint=float(abs(ab[2]-l[-1,1,1:]).max()))
    assert max(chk.values())<.01,chk
    save('match',logits=l,doses=doses,split=ab,truth=truth)
    labels=[prefix+key+'_'+name for prefix in ['','eq_']for key in ['free','g']for name in ['omit']+axes]
    write(s.out/'arms.json',labels);write(s.out/'audit.json',chk)
    full(gpu(y));s.log('scored',98)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4744);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4744,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
