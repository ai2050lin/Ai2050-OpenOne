from p4726_retry import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,norm
from p4723_run import parts
from p4729_model import *
def probes(h,a,b,z,clean,frozen,audit):
    g,u=parts(b,h+a)
    def sci(y):return y.reshape(-1,4,2,2,y.shape[-1])[:,:,0]
    ga,gb=pair(sci(g));ua,ub=pair(sci(u));za,zb=pair(sci(z))
    w=b.mlp.down_proj.weight.T
    G=((ga-gb)*(ua+ub)*.25)@w
    d=((za-zb)*.5)@w
    X=frame(cpu(G).reshape(-1,2,s.H).astype(float),cpu(d).reshape(-1,2,s.H).astype(float))
    W,U,L=frozen['W'],frozen['U'],float(frozen['L'])
    E=(X@U)@U.T
    rng=np.random.default_rng(4729)
    v=rng.normal(size=X.shape)
    v=unit(v-(v*X).sum(-1,keepdims=True)*X)
    alpha=(E*E).sum(-1,keepdims=True)
    sham=alpha*X+np.sqrt(alpha*(1-alpha))*v
    audit['null']=float(abs((X-E)@W).max())
    audit['norm']=float(abs((sham**2-E**2).sum(-1)).max())
    audit['axis']=float(abs((X**2).sum(-1)-1).max())
    audit['split']=float(abs(cpu((g*u)-z)).max()/(float(z.abs().max())+1e-12))
    np.savez(s.out/'source.npz',X=X,E=E,sham=sham,Y=X@W,alpha=alpha,L=L)
    y=(z@w).reshape(-1,4,2,2,s.H)
    states=[];keys=[]
    def add(label,data):
        keys.append(label);states.append(data.cpu().contiguous())
    def plus(key,m,v):
        add(key+'+',m+v);add(key+'-',m-v)
    add('clean',clean)
    for j,ref in enumerate([[1,0,3,2],[3,2,1,0]]):
        dy=((y-y[:,ref])*.5).reshape_as(clean)
        mid=clean-dy
        add(f'm{j}',mid);add(f'restore{j}',mid+dy)
        for i,idx in enumerate([[0,0,1,1],[2,3,3,2]]):
            def expand(v):
                h=gpu(v.reshape(-1,4,s.H)[:,idx]).float()
                h[:,1::2]*=-1
                return h.reshape(-1,s.H).repeat_interleave(4,dim=0)*L
            for k in range(4):
                label=f'{j}{i}{k}'
                full=expand(X[:,k])
                plus(label+'full',mid,full)
                plus(label+'half',mid,full*.5)
                if j==0:
                    for typ,data in [('proj',E),('rest',X-E),('fake',sham),('left',X-sham)]:
                        plus(label+typ,mid,expand(data[:,k]))
        if not j:
            for i,axis in enumerate(frozen['fixed']):
                plus('fixed'+str(i),mid,gpu(axis).float())
    write(s.out/'arms.json',keys)
    return keys,states
@t.no_grad()
def run(doc):
    D=doc['model']['blocks'];at=D-4
    test=doc['rows'];N=len(test);rows=test+doc['train']
    x,p=runner.inputs([r['ids']for r in rows])
    idx=gpu([i for i in range(N,len(rows))]+[i for i,r in enumerate(test)if r['form']=='n'])
    lo=gpu([r['lo'] for r in rows])[idx];end=gpu([r['end'] for r in rows])[idx]-1
    mask=((ar(s.W)>=lo[:,None])&(ar(s.W)<=end[:,None])).float()
    mask/=mask.sum(-1,keepdim=True)
    j=ar(N);audit={};trace=[];pred=[]
    frozen=np.load(R/f'{s.tag}_W.npz')
    for k in range(D):
        if k%4==0:check_write(R,6<<30)
        if k<=at:
            pool=(mask[:,None]@x[idx]).squeeze(1)
            pred.append(forecast(cpu(pool),cpu(x[idx,end]),cpu(x[idx,p[idx]]),frozen['train'],k))
            del pool
        if k==at:
            f=s.out/'forecast.npy';np.save(f,np.stack(pred))
            write(s.out/'forecast_hash.json',dict(sha=sha(f),before=k,when=time.strftime('%F %T')))
            s.log('sealed forecasts through hs'+str(k),50)
            x=x[:N].clone();p=p[:N]
        with s.layers(k)as(b,):
            if k<at:
                for v in x.split(32):v.copy_(b(v,position_embeddings=s.rot,use_cache=False))
                del v
                s.log('B'+str(k),int(50*(k+1)/at))
                continue
            h=x[j,p]
            z,a,kv=natural(b,x,p,j<N,k>at)
            if k==at:
                keys,states=probes(h,a,b,z,x[j,p],frozen,audit)
            scores=[]
            for i in range(0,len(states),8):
                tmp=t.stack(states[i:i+8]).cuda()
                if k>at:
                    step(b,kv,tmp,p)
                    if k<D-1:
                        for q,m in enumerate(tmp.cpu().unbind()):states[i+q]=m
                scores.append(cpu(last_score(tmp)))
                del tmp
            trace.append(np.concatenate(scores))
            del h,z,a,kv
        t.cuda.empty_cache();s.log('B'+str(k),54+15*(k-at))
    trace=np.stack(trace)
    base=cpu(last_score(x[j,p]))
    np.save(s.out/'base.npy',base);np.save(s.out/'trace.npy',trace)
    for label in ['clean','restore0','restore1']:
        audit[label]=float(abs(trace[-1,keys.index(label)]-base).max())
    write(s.out/'audit.json',audit)
    assert np.isfinite(trace).all() and max(audit.values())<.005,audit
def main(tag):
    check_write(R,10<<30)

    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4729);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4729,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
