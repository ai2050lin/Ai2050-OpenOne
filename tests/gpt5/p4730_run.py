"""Cross the last three layers' prefix caches with the post-MLP state. Zero-based positions."""
from p4726_retry import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step
from p4730_predict import *
def vectors(tag):
    f=np.load(prev29/f'{tag}_W.npz')
    x=f['fixed'][:4];U=f['U'];e=(x@U)@U.T
    rand=np.random.default_rng(4730).normal(size=(s.H,4))
    rand=np.linalg.qr(rand)[0].T*float(f['L'])
    a=np.stack([x,e,x-e,f['fixed'][4:],rand])
    assert abs((a[2]@f['W'])).max()<1e-8
    np.save(s.out/'axes.npy',a)
    return gpu(a).float()
def init(h,axes,mode):
    axes=axes[:(5 if mode=='own' else 3 if mode=='name' else 1)].flatten(0,1)
    v=[]
    for base in (h,h[ar(len(h))^1]):
        out=[base]
        for a in axes:out.extend([base+a,base-a])
        v.extend([z.cpu()for z in out]if mode=='own' else out)
    return v
def advance(states,b,mem,pos,mode,last):
    y=[]
    for i in range(0,len(states),8):
        q=t.stack(states[i:i+8]).cuda()
        step(b,mem,q,pos)
        y.append(cpu(last_score(q)))
        if not last:
            v=q.cpu() if mode=='own' else q
            states[i:i+len(q)]=v.unbind(0)
        del q
    return np.concatenate(y)
@t.no_grad()
def run(doc):
    rows=doc['rows'];n=doc['n'];nr=doc['real']
    D=doc['model']['blocks'];at=D-4
    axes=vectors(s.tag)
    f=Prediction(s.tag,doc)
    ix=gpu(doc['idx']);eq=gpu(doc['eq']);j=ar(n)
    x,p=runner.inputs([u['ids']for u in rows])
    end=gpu([u['end']for u in rows]);lo=gpu([u['lo']for u in rows])
    span=((ar(s.W)>=lo[:,None])&(ar(s.W)<end[:,None]))
    assert t.equal(p[ix[eq]],p[ix[eq^1]])and t.equal(eq^1,eq[ar(len(eq))^1])
    assert t.equal(span[ix[eq]],span[ix[eq^1]])
    masks=span.float()/span.sum(1,keepdim=True)
    audit={};states={};traces={m:[]for m in ('own','name','K','V')}
    for k in range(D):
        if k%4==0:check_write(R,5<<30)
        if k in (0,8,14):
            pool=cpu((masks[:,None]@x).squeeze(1))
            h=cpu(x[ar(len(p)),p])
            f.layer(k,pool,h)
            del pool,h
            if k==14:
                path=s.out/'forecast.npz';np.savez(path,**f.out)
                write(s.out/'forecast_hash.json',dict(sha=sha(path),when=time.strftime('%F %T'),before=k))
                s.log('sealed before B14',int(65*k/at));del f
                x=x[:nr];p=p[:nr]
        with s.layers(k)as(b,):
            if k<at:
                for a in x.split(40):a.copy_(b(a,position_embeddings=s.rot,use_cache=False))
                del a
                s.log('B'+str(k),int(65*(k+1)/at))
                continue
            # Auxiliary natural rows do not need cache. Keep their scores for the identity screen.
            for a in x[n:].split(40):a.copy_(b(a,position_embeddings=s.rot,use_cache=False))
            del a
            z,att,kv=natural(b,x[:n],p[:n],j<n,k>at)
            if k==at:
                write0=(z@b.mlp.down_proj.weight.T)[ix]
                mid=x[ix,p[ix]]-.5*(write0-write0[ar(len(ix))^1])
                audit['mid']=float((mid+.5*(write0-write0[ar(len(ix))^1])-x[ix,p[ix]]).abs().max())
                # Natural no-op reproduces unmodified suffix. The paired midpoint is the experimental center.
                replay=x[j,p[:n]][None]
                for mode in traces:
                    states[mode]=init(mid if mode=='own' else mid[eq],axes,mode)
                del mid,write0
            else:
                step(b,kv,replay,p[:n])
                for mode in traces:
                    if mode=='own':mem=tuple(a[ix]for a in kv);pos=p[ix]
                    else:
                        dest=ix[eq];source=ix[eq^1]
                        mask=span[dest,None,:,None]
                        mem=tuple(t.where(mask,a[source],a[dest])if mode in ('name',q)else a[dest] for a,q in zip(kv,['K','V']))
                        pos=p[dest]
                        if mode=='name':
                            for y,a in zip(mem,kv):
                                assert t.equal(y,t.where(mask,a[source],a[dest]))
                    traces[mode].append(advance(states[mode],b,mem,pos,mode,k==D-1))
                    del mem
            del z,att,kv
        t.cuda.empty_cache();s.log('B'+str(k),68+10*(k-at))
    base=cpu(last_score(x[ar(nr),p]));np.save(s.out/'base.npy',base)
    audit['clean']=float(abs(cpu(last_score(replay[0]))-base[:n]).max())
    for mode,v in traces.items():
        y=np.stack(v)
        assert np.isfinite(y).all()
        np.save(s.out/(mode+'.npy'),y)
    write(s.out/'audit.json',audit)
    assert np.isfinite(base).all()and max(audit.values())<.005,audit
def main(tag):
    check_write(R,10<<30)

    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4730);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4730,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
