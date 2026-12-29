"""Post hoc: distinguish targeted repair from high-amplitude updates."""
from p4732_run import *
A=R/'amp'
@t.no_grad()
def go(tag):
    d=R/tag
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    doc=read(R/f'{tag}.json')
    idx=np.array([j for j,r in enumerate(doc['rows'][256:]) if r['split']=='new'])
    rr=[doc['rows'][256+j]for j in idx]
    D=doc['model']['blocks']
    s.tag=tag;s.folder=MODELS[tag];s.out=A/tag;s.out.mkdir()
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        t.manual_seed(4732);t.set_float32_matmul_precision('highest')
        s.start=time.time();s.log('pair control',0)
        cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
        with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
        s.H=cfg.hidden_size;s.init_scores()
        x,p=runner.inputs([r['ids']for r in rr]);j=ar(len(p))
        n,r,bg=init_cache(rr,p)
        for k in range(D):
            with s.layers(k)as(b,):
                if k<14:
                    for h in x.split(32):h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
                elif k<=D-6:
                    if k==14:state=x[j,p].clone()
                    z,_,mem=natural(b,x,p,j>=0,True)
                    outs=[];zz=[]
                    for sl in j.split(40):
                        pos=p[sl];rot=tuple(a[0,pos][:,None] for a in s.rot)
                        mask=(ar(s.W)<=pos[:,None])&~(n|r)[sl]
                        hook=b.mlp.down_proj.register_forward_pre_hook(lambda m,args:zz.append(args[0][:,0]))
                        try:outs.append(b(state[sl,None],position_embeddings=rot,past_key_values=Cache(mem,sl,pos),attention_mask=mask[:,None,None],use_cache=False)[:,0])
                        finally:hook.remove()
                    state=t.cat(outs)
                    if k==D-6:
                        off=t.cat(zz);W=b.mlp.down_proj.weight
                        disc=np.load(d/'discover.npz');ix=gpu(disc['ix'][:32]);act=gpu(disc['active'])
                        donor=(j+4)%len(j)
                        assert all(rr[i]['role']==rr[v]['role']and rr[i]['frame']==rr[v]['frame']and rr[i]['name']!=rr[v]['name']for i,v in enumerate(cpu(donor)))
                        f=np.load(d/'forecast.npz')
                        values={'True':z[:,ix],'Active':z[:,act],'wrong':z[donor][:,ix],'mean':gpu(f['mean'][idx,:32]),'h14':gpu(f['h14'][idx,:32])}
                        arms0={'natural':x[j,p],'both':state};norms={};diffs={};magerr=[]
                        for key,value in values.items():
                            ind=act if key=='Active'else ix
                            diff=(value-off[:,ind])@W[:,ind].T
                            mag=diff.norm(dim=-1,keepdim=True)
                            arms0['both'+key]=state+diff;norms[key]=mag;diffs[key]=diff
                        for key in list(values)[1:]:
                            amp=t.minimum(norms['True'],norms[key])
                            for src0 in ('True',key):
                                delta=diffs[src0]*(amp/norms[src0].clamp_min(1e-10))
                                magerr.append(float(abs(delta.norm(dim=-1,keepdim=True)-amp).max()))
                                arms0[key+'_'+src0]=state+delta
                        y=t.stack(list(arms0.values()))
                        write(s.out/'arms.json',list(arms0))
                        save('norm',donor=donor,**norms)
                        del arms0,diffs
                else:
                    _,_,mem=natural(b,x,p,j>=0,True)
                    for h in y.split(6):step(b,mem,h,p)
            s.log('B'+str(k),int(95*(k+1)/D))
        full(y)
        v=np.load(s.out/'scores.npz')['logits']
        old=np.load(d/'scores.npz')['logits'][:,idx]
        before=read(d/'arms.json');after=read(s.out/'arms.json')
        err={key:float(abs(v[after.index(key)]-old[before.index(key)]).max()) for key in after if key in before}
        err['mag']=max(magerr)
        write(s.out/'audit.json',err)
        assert max(err.values())<.01,err
        s.log('complete',100)
        write(s.out/'done.json',{p.name:sha(p)for p in s.out.iterdir() if p.is_file()})
if __name__=='__main__':
    check_write(A,2<<30)
    if sys.argv[1]=='serial':
        A.mkdir()
        write(A/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [R/'amp.md',src/'p4732_amp.py',R/'seal.json',*[R/v/'done.json'for v in MODELS]]})
        run_serial(__file__)
    else:
        for file in [A/'seal.json',R/'seal.json']:
            for f,h in read(file).items():assert sha(ROOT/f)==h
        go(sys.argv[1])
