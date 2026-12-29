"""Causal tests of independent-reference, projection-matched, and signed depth controls."""
from p4740_run import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,seal
from p4745_predict import *
names=['omit','own','shared','sharedWrong','ind','indWrong','matched','matchedWrong','parallel','random','replace','rescue','wrongRescue','selfRescue','matchedRescue','matchedWrongRescue','reverse']
def arms(N,W):
    i=ar(len(N));D=(W-W[i^2])*.5
    amp=D.norm(dim=1,keepdim=True);e=F.normalize(D,dim=-1)
    def pair(k):return [F.normalize(W[i^j]-W[i^k],dim=-1)for j in [1,5]]
    b,c=pair(3);v,w=pair(7)
    proj=lambda u:(u*e).sum(1,keepdim=True)
    z=.5*(proj(v)+proj(w))
    def match(u):return z*e+(1-z.square()).clamp_min(0).sqrt()*F.normalize(u-proj(u)*e,dim=-1)
    p,q=match(v),match(w)
    dd=t.stack([e,b,c,v,w,p,q,match(t.randn_like(v))])
    chk=dict(norm=float((dd.norm(dim=-1)-1).abs().max()),angle=float((proj(p)-proj(q)).abs().max()))
    assert amp.min()>1e-6 and max(chk.values())<1e-5
    drop=N-D;repl=N-2*D
    states=t.stack([drop,N,*[drop+amp*j for j in [b,c,v,w,p,q,z*e,dd[-1]]],repl,
                    repl+2*amp*v,repl+2*amp*w,repl+2*D,repl+2*amp*p,repl+2*amp*q,drop-amp*v])
    return states,chk
def segment(layers,x,p,h):
    i=ar(len(p));allkv=[]
    for b in layers:
        _,_,kv=natural(b,x,p,i>=0,True)
        allkv.append(kv)
    def read(v):
        rms=(v.square().mean(-1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
        score=last_score(v)
        return t.stack([score,score*(rms/rms[:1])])
    traj=[read(h[:8])]
    alt=t.stack([h[:8].clone()for _ in range(3)])
    for b,kv in zip(layers,allkv):
        step(b,kv,h,p)
        traj.append(read(h[:8]))
        step(b,kv,alt[0],p,'att')
        step(b,kv,alt[1],p,'mlp')
        # Freeze both output increments to the omission branch. Residual transports displacement.
        alt[2].add_((h[0]-alt[2,0]).unsqueeze(0))
    tr=t.stack(traj)
    test=last_score(x[i,p])
    assert abs(tr[-1,0,1]-test).max()<.01
    return [cpu(z)for z in (h,tr,last_score(alt),test)]
@t.no_grad()
def run(doc):
    rows=doc['rows'];cut=doc['model']['blocks']-5;n=len(rows)
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(n);fs={};track=[]
    for k in range(cut+1):
        if k in (0,8,14):fs['h'+str(k)]=cpu(features(x,p,rows))
        if k==14:
            A=x[ii,p]
            out=forecasts(s.tag,rows,fs)
            save('early',**out,**fs);seal('early');fs.clear()
            s.log('predictions sealed',int(54*k/cut))
        if k>=14:track.append(cpu(x[ii,p]))
        if k==cut:break
        with s.layers(k)as(b,):
            for z in x.split(32):z.copy_(b(z,position_embeddings=s.rot,use_cache=False))
        s.log('B'+str(k),int(54*(k+1)/cut))
    N=x[ii,p];h,chk=arms(N,N-A)
    save('track',pos=p,late=np.stack(track))
    before=x.cpu();del x,z,A,N,track;t.cuda.empty_cache()
    chunks=[]
    with s.layers(cut,5)as layers:
        for start in range(0,n,128):
            sl=slice(start,start+128)
            chunks.append(segment(layers,before[sl].cuda(),p[sl],h[:,sl].contiguous()))
            t.cuda.empty_cache()
            s.log('suffix rows '+str(min(n,start+128))+'/'+str(n),54+int(36*min(n,start+128)/n))
    del h,before;t.cuda.empty_cache()
    y,tr,alt,test=[np.concatenate(z,axis=k)for z,k in zip(zip(*chunks),[1,3,2,0])]
    chk.update(native=float(abs(tr[-1,0,1]-test).max()),restore=float(abs(y[1]-y[13]).max()),
               omit=float(abs(alt[:,0]-tr[-1,0,0]).max()))
    assert max(chk.values())<.01,chk
    save('branches',traj=tr,clamp=alt,test=test)
    write(s.out/'arms.json',names);write(s.out/'audit.json',chk)
    full(gpu(y));s.log('scored',98)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4745);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4745,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
