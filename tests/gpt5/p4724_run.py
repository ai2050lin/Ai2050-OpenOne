"""Unmodified prefixes and equal-norm counterfactual group writings."""
from p4723_run import parts,s,t,runner,cpu,gpu,ar,natural,replay,last_score,platform,traceback,run_serial
from p4724_predict import *
def norm(x):return x.norm(dim=-1,keepdim=True)
def unit24(x):return t.nn.functional.normalize(x,dim=-1)
def cos24(a,b):return (unit24(a)*unit24(b)).sum(-1)
def capture(h,a,b,n,z):
    # side dimension 1; branch names denote the factor which differs.
    gu=parts(b,h+a)
    g,u=[v.view(n,2,2,2,-1) for v in gu]
    w=b.mlp.down_proj.weight
    avg=lambda v:(v[:,0]+v[:,1])*.5
    diff=lambda v:(v[:,0]-v[:,1])*.5
    G=(diff(g)*avg(u))@w.T
    U=(diff(u)*avg(g))@w.T
    d=diff(z.view(n,2,2,2,-1))@w.T
    err=float(norm(G+U-d).max()/norm(d).max())
    assert err<.0002,err
    metrics=t.stack([norm(G)[...,0],norm(U)[...,0],norm(d)[...,0],cos24(G,U),cos24(G,d),cos24(U,d),cos24(G,G.flip(2)),cos24(U,U.flip(2)),cos24(d,d.flip(2))],-1)
    return G,U,d,cpu(metrics),err
def inject(clean,G,U,d,ds,key,audit):
    n=len(ds)
    # residual step is half of the natural two-species contrast
    clean=clean.view(n,2,2,2,-1)
    both=lambda a:t.stack([a,-a],1)
    base=clean-both(d)
    L=norm(d)
    idx={(v['i'],v['form']):i for i,v in enumerate(ds)}
    cross=gpu([idx.get((v['i'],'n'if v['form']=='alias'else 'alias'),i)for i,v in enumerate(ds)])
    wrong=[]
    for i,r in enumerate(ds):
        wrong.append(next((i+j)%n for j in range(1,n) if ds[(i+j)%n]['form']==r['form'] and ds[(i+j)%n]['i']!=r['i']))
    rand=t.randn_like(d);u=unit24(d)
    perp=G-u*(G*u).sum(-1,keepdim=True)
    directions=[G,-G,U,-U,d,-d,perp,-perp,rand,-rand,d.flip(2),d[cross],d[gpu(wrong)]]
    out=[clean,base];errs=[]
    for v in directions:
        step=L*unit24(v)
        errs.append(float(((norm(step)-L).abs()/L).max()))
        out.append(base+both(step))
    out.extend([clean-both(G),clean-both(U)])
    assert len(arms)==len(out)
    audit[key+'_equal']=max(errs)
    audit[key+'_orth']=float(cos24(d,perp).abs().max())
    assert max(errs)<1e-5 and audit[key+'_orth']<.001
    np.savez(s.out/f'{key}_paths.npz',G=cpu(G),U=cpu(U),d=cpu(d),cross=cpu(cross),wrong=wrong)
    return t.stack(out).flatten(1,4)
def early(x,p,rows,n,k):
    j=ar(8*n)
    ii=j[::4]
    mask=gpu([[r['lo']<=l<r['end']for l in range(s.W)] for r in rows[:n*8:4]]).float()
    end=gpu([r['end']-1 for r in rows[:n*8:4]])
    pooled=(mask[:,None]@x[ii]).squeeze(1)/mask.sum(1,keepdim=True)
    np.savez(s.out/f'h{k}.npz',name=cpu(pooled),end=cpu(x[ii,end]),last=cpu(x[j,p[j]]))
    if k==0:
        meta=np.zeros((n*2,514))
        for i,r in enumerate(rows[:n*8:4]):
            ids=r['ids'][r['lo']:r['end']]
            for token in ids:meta[i,token%512]+=1
            meta[i,-2:]=len(ids)/5,int(r['form']=='alias')
        np.save(s.out/'lex.npy',meta)
@t.no_grad()
def run(doc,tag):
    ds=doc['records'];n=len(ds);dev=sum(x['split']=='dev' for x in ds)
    assert all(d['split']==('dev'if i<dev else 'test')for i,d in enumerate(ds))
    rows=doc['rows'];N=n*8;cut=dev*8
    x,p=runner.inputs([r['ids']for r in rows])
    D=doc['model']['blocks'];at=D-4
    trace=[];audit={};errs=[];pf=[]
    end=gpu([r['end']-1 for r in rows[:N]])
    for k in range(at):
        if k%4==0:check_write(R,7<<30)
        if k in (0,8,14):early(x,p,rows,n,k)
        j=ar(N);h=x[j,p[:N]]
        chk=x[j,end].view(n,2,4,-1)
        pf.append(float((chk-chk[:,:,:1]).abs().max()))
        with s.layers(k)as(b,):
            z,a,_=natural(b,x,p,ar(len(x))<N,False)
            G,U,d,rec,err=capture(h,a[:N],b,n,z[:N])
            trace.append(rec);errs.append(err)
            del G,U,d,z,a,h,chk
        s.log('B'+str(k),int((k+1)*76/at))
    # At B(D-4) only discovery rows are used until forecasts are frozen.
    audit['prefix']=max(pf)
    assert audit['prefix']<.005
    parts24=[]
    for part,start,stop,basepct in [('dev',0,cut,76),('test',cut,N,87)]:
        if part=='test':
            seal_predict(s.out,dev,ds)
            s.log('prediction sealed before heldout interventions',87)
        panel=ds[start//8:stop//8]
        count=len(panel)
        y=x[start:stop];pos=p[start:stop];j=ar(len(y));cur=[]
        for k in range(at,D):
            with s.layers(k)as(b,):
                h=y[j,pos]
                z,a,kv=natural(b,y,pos,j<len(y),k>at)
                G,U,d,rec,err=capture(h,a,b,count,z)
                cur.append(rec);errs.append(err)
                if k==at:ops=inject(y[j,pos],G,U,d,panel,part,audit)
                else:replay(b,kv,ops,pos)
                del z,a,kv,G,U,d,h
            s.log(part+' B'+str(k),basepct+2*(k-at+1))
        scores=cpu(last_score(ops)).reshape(len(arms),count,2,2,2,17)
        orig=cpu(last_score(y[j,pos])).reshape(count,2,2,2,17)
        audit[part+'_replay']=float(abs(scores[0]-orig).max())
        audit[part+'_addback']=float(abs(scores[6]-orig).max())
        assert max(audit[part+'_replay'],audit[part+'_addback'])<.005
        np.save(s.out/(part+'.npy'),scores)
        parts24.append(np.stack(cur))
        del ops,y
    for k in range(at,D):
        with s.layers(k)as(b,):
            natural(b,x[N:],p[N:],ar(len(x)-N)<0,False)
        s.log('controls B'+str(k),96+k-at)
    audit['decomposition']=max(errs)
    np.save(s.out/'base.npy',cpu(last_score(x[ar(len(x)),p])))
    np.save(s.out/'trace.npy',np.concatenate([np.stack(trace),np.concatenate(parts24,axis=1)]))
    write(s.out/'audit.json',audit)

def main(tag):
    check_write(R,10<<30)
    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4724);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4724,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc,tag)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:main(sys.argv[1])
