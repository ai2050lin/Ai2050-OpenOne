"""Exploratory follow-up. Match realised B34/B26 group interventions row by row."""
from p4737_run import *
@t.no_grad()
def run(doc):
    rows=doc['rows'];D=doc['model']['blocks'];at=D-6;heads=doc['model']['heads']
    d=R/s.tag;u=np.load(d/'map.npz');chosen=u['chosen'];idx=gpu(u['idx']);j=read(d/'meta.json')['unit']
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(len(p));chk={}
    span=gpu([[q in r['N']or q in r['R']for q in range(s.W)]for r in rows])
    # PR is restored natural residual at B32, with NR mask only at B33 and B34
    A=read(d/'arms.json');prior=np.load(d/'scores.npz')['logits']
    for k in range(D):
        with s.layers(k)as(b,):
            if k<at-1:
                for h in x.split(32):h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
                if k==at-2:state=x[ii,p][None].expand(2,-1,-1).clone()
            else:
                _,_,kv=natural(b,x,p,ii>=0,True)
                if k<=at:
                    state,ao,z=masked(b,kv,p,state,span,int(chosen[k,0]),heads,idx)
                    if k==at:
                        old=gpu(u['z'])
                        chk['z']=float(abs(z[1]-old[A.index('PR')]).max())
                        W=b.mlp.down_proj.weight[:,idx]
                        keep=[i for i in range(32)if i!=j]
                        def delta(ids):return (old[1][:,ids]-old[A.index('PR')][:,ids])@W[:,ids].T
                        G=delta(keep);C=delta([i+32 for i in keep]);r=t.minimum(G.norm(dim=1),C.norm(dim=1))
                        change=[F.normalize(v,dim=1)*r[:,None] for v in (G,C,t.randn_like(G))]
                        chk['norm']=max(float(abs(v.norm(dim=1)-r).max()) for v in change)
                        save('intensity',norm=r,g=G.norm(dim=1),c=C.norm(dim=1))
                        labels=['PR','G','-G','C','-C','random','-random']
                        y=state[1]+t.stack([t.zeros_like(G)]+[sgn*v for v in change for sgn in [1,-1]])
                        fixed=y.clone()
                else:
                    step(b,kv,fixed,p,'mlp');step(b,kv,y,p)
                del kv
        s.log('B'+str(k),int(96*(k+1)/D))
    chk['PR']=float(abs(last_score(y[0])-gpu(prior[A.index('PR')])).max())
    chk['clamp']=float(abs(last_score(y[0])-last_score(fixed[0])).max())
    write(s.out/'audit.json',chk);assert max(chk.values())<.01,chk
    write(s.out/'arms.json',labels+['late_'+l for l in labels[1:]])
    full(t.cat([y,fixed[1:]]))
def go(tag):
    check_write(R,6<<30)
    for f,h in read(R/'matched.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/'matched'/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir();t.manual_seed(4737);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4737,seal=sha(R/'matched.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
