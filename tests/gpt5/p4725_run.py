"""Equal path lengths, actual recipient suffix cache. Only the final residual is intervened on."""
from p4724_run import parts,s,t,runner,cpu,gpu,ar,natural,replay,last_score,platform,traceback,run_serial,norm,unit24,cos24,early
from p4725_predict import *
def paths(b,h,n):
    g,u=parts(b,h)
    g,u=[v.view(n,2,2,2,-1) for v in (g,u)]
    avg=lambda x:(x[:,0]+x[:,1])/2
    dif=lambda x:(x[:,0]-x[:,1])/2
    x,y=dif(g)*avg(u),dif(u)*avg(g)
    w=b.mlp.down_proj.weight.T
    return x@w,y@w,cos24(x,y)
def inject(b,h,a,clean,G,U,d,ds,audit):
    n=len(ds)
    other=lambda x:x.view(n,2,2,2,-1).flip(3).reshape_as(x)
    AG,AU,_=paths(b,h+other(a),n)
    HG,HU,_=paths(b,other(h)+a,n)
    clean=clean.view(n,2,2,2,-1)
    both=lambda v:t.stack([v,-v],1)
    base=clean-both(d)
    L=norm(d)
    idx={(r['i'],r['form']):i for i,r in enumerate(ds)}
    cross=[idx.get((r['i'],'alias'if r['form']=='n'else 'n'),i)for i,r in enumerate(ds)]
    wrong=[next((i+j)%n for j in range(1,n)if ds[(i+j)%n]['form']==r['form']and ds[(i+j)%n]['group']==r['group'])for i,r in enumerate(ds)]
    rand=t.randn_like(d);u=unit24(d)
    perp=G-u*(G*u).sum(-1,keepdim=True)
    out=[clean,base];errs=[]
    for v in (G,-G,U,-U,d,-d,perp,-perp,rand,-rand,G.flip(2),U.flip(2),d.flip(2),AG,AU,HG,HU,d[gpu(cross)],d[gpu(wrong)]):
        step=L*unit24(v)
        errs.append(((norm(step)-L).abs()/L).max())
        out.append(base+both(step))
    out.extend([clean-both(G),clean-both(U)])
    audit['equal']=float(t.stack(errs).max());audit['orth']=float(cos24(d,perp).abs().max())
    assert len(arms)==len(out) and audit['equal']<1e-5 and audit['orth']<.001
    np.savez(s.out/'paths.npz',G=cpu(G),U=cpu(U),d=cpu(d),cross=cross,wrong=wrong)
    return t.stack(out).flatten(1,4)
@t.no_grad()
def run(doc,tag):
    ds=doc['records'];n=len(ds);rows=doc['rows'];N=n*8
    x,p=runner.inputs([r['ids']for r in rows])
    D=doc['model']['blocks'];at=D-4
    trace=[];pf=[];errs=[];audit={}
    end=gpu([r['end']-1 for r in rows[:N]])
    j=ar(N);pos=p[:N]
    for k in range(D):
        if k%4==0:check_write(R,7<<30)
        if k in (0,8,14):early(x,p,rows,n,k)
        if k==14:
            freeze25(s.out)
            s.log('forecasts sealed at hs14',int(95*k/D))
        h=x[j,pos]
        chk=x[j,end].view(n,2,4,-1)
        pf.append(float((chk-chk[:,:,:1]).abs().max()))
        with s.layers(k)as(b,):
            z,a,kv=natural(b,x,p,ar(len(x))<N,k>at)
            G,U,pre=paths(b,h+a[:N],n)
            zv=z[:N].view(n,2,2,2,-1)
            d=((zv[:,0]-zv[:,1])*.5)@b.mlp.down_proj.weight.T
            err=float(norm(G+U-d).max()/norm(d).max())
            assert err<.0002,err
            errs.append(err)
            trace.append(cpu(t.stack([norm(G)[...,0],norm(U)[...,0],norm(d)[...,0],cos24(G,U),cos24(G,d),cos24(U,d),cos24(G,G.flip(2)),cos24(U,U.flip(2)),cos24(d,d.flip(2)),pre],-1)))
            if k==at:ops=inject(b,h,a[:N],x[j,pos],G,U,d,ds,audit)
            elif k>at:replay(b,kv,ops,pos)
            del z,a,kv,zv,G,U,d,h,chk
        s.log('B'+str(k),int(96*(k+1)/D))
    base=cpu(last_score(x[ar(len(x)),p]))
    scores=cpu(last_score(ops)).reshape(len(arms),n,2,2,2,17)
    orig=base[:N].reshape(n,2,2,2,17)
    audit.update(prefix=max(pf),decomposition=max(errs),replay=float(abs(scores[0]-orig).max()),addback=float(abs(scores[6]-orig).max()))
    write(s.out/'audit.json',audit)
    assert np.isfinite(scores).all()and max(audit.values())<.005
    np.save(s.out/'base.npy',base);np.save(s.out/'scores.npy',scores);np.save(s.out/'trace.npy',np.stack(trace))
def main(tag):
    check_write(R,10<<30)
    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4725);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4725,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
