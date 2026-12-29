"""P4743 - fixed amplitude across true, wrong and independent directions and Gate clamps."""
from p4740_run import masked,s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,readrows,capture,seal,products
from p4743_predict import *
def branch(b,kv,v,p,key):
    if key=='both':
        step(b,kv,v,p,'mlp')
        return
    def freeze(y):
        z=y.reshape(len(v),-1,y.shape[-1])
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
    end=doc['model']['blocks'];cut=end-5;rows=doc['rows'];n=len(rows)
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(n);fs={};chk={}
    reuse=(s.out/'early.json').exists()
    if reuse:
        assert sha(s.out/'early.npz')==read(s.out/'early.json')['sha']
        oldf=np.load(s.out/'early.npz')
    for k in range(cut):
        if k in (0,8,14):
            fs[k]=cpu(features(x,p,rows))
            if reuse:assert np.array_equal(oldf['h'+str(k)],fs[k])
        if k==14:
            A=x[ii,p]
            if not reuse:
                out=predict(s.tag,rows,fs)
                save('early',**out,**{'h'+str(i):v for i,v in fs.items()});seal('early')
            fs.clear();s.log('predictions sealed',int(60*k/cut))
        with s.layers(k)as(b,):
            for j in range(0,n,32):
                z=x[j:j+32];z.copy_(b(z,position_embeddings=s.rot,use_cache=False))
        s.log('B'+str(k),int(60*(k+1)/cut))
    N=x[ii,p];w=N-A;D=(w-w[ii^4])/2;drop=N-D
    def fit(d):
        assert (d.norm(dim=1)>1e-7).all()
        return F.normalize(d,dim=1)*D.norm(dim=1,keepdim=True)
    alt=fit(D[ii^2]);third=fit(w[ii^10]-w[ii^6]);ind=fit(D[ii^10])
    for key,r in zip(['alt','third','ind'],[alt,third,ind]):
        chk[key]=float((r.norm(dim=1)/D.norm(dim=1)-1).abs().max())
    # Omit as index zero for every clamp. A,B,C,D are objects; prime changes surface name.
    base=t.stack([drop,N,drop+alt,drop-alt,drop+third,drop+ind,drop-ind,drop+alt*.5,drop+D])
    arms={'free':base,'g':base[:7].clone(),'first':base[:3].clone(),'last':base[:3].clone(),
          'u':base[:3].clone(),'both':base[:3].clone()}
    if reuse:
        state=np.load(s.out/'state.npz')
        assert np.array_equal(state['terminal'],cpu(N)) and np.array_equal(state['early'],cpu(A))
    else:save('state',early=A,terminal=N,pos=p)
    arms={k:v.cpu()for k,v in arms.items()};del base,z
    del A,N,w,alt,third,ind,D,drop
    t.cuda.empty_cache()
    levels=[]
    for k in range(cut,end):
        with s.layers(k)as(b,):
            _,_,kv=natural(b,x,p,ii>=0,True)
            summaries=[]
            for key,buf in arms.items():
                v=buf.cuda()
                if key=='free' or (key=='first'and k>=cut+2)or(key=='last'and k<cut+2):
                    for batch in v.split(4):step(b,kv,batch,p)
                else:branch(b,kv,v,p,'g' if key in ['first','last']else key)
                summaries.append(cpu(last_score(v[:3])))
                buf.copy_(v);del v
            del kv
            levels.append(np.stack(summaries))
        t.cuda.empty_cache()
        s.log('suffix B'+str(k),60+6*(k-cut+1))
    labels=[key+'_'+name for key,v in arms.items()for name in ['omit','own','alias','reverse','third','ind','indrev','half','restore'][:len(v)]]
    base=arms['free'].cuda()
    for key,v in arms.items():chk[key]=float(abs(last_score(v[0].cuda())-last_score(base[0])).max())
    chk['native']=float(abs(last_score(base[1])-last_score(x[ii,p])).max())
    chk['restore']=float(abs(last_score(base[8])-last_score(base[1])).max())
    assert max(chk.values())<.01,chk
    save('stages',scores=np.stack(levels))
    write(s.out/'arms.json',labels);write(s.out/'audit.json',chk)
    del x,v,base,batch
    t.cuda.empty_cache()
    # full() uses arm 0 for KL, hence compare to omitted state
    y=t.cat(list(arms.values())).cuda()
    del arms
    full(y);s.log('scored',98)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    for f,h in read(R/'retry.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4743);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4743,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
