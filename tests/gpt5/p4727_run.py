from p4726_retry import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,norm
from p4723_run import parts
from p4727_basis import *
def inject(b,h,a,z,x,audit):
    g,u=parts(b,h+a)
    pair=lambda y:y.reshape(250,2,2,2,-1)
    dif=lambda y:(pair(y)[:,:,0]-pair(y)[:,:,1])*.5
    G=(dif(g)*(pair(u)[:,:,0]+pair(u)[:,:,1])*.5)@b.mlp.down_proj.weight.T
    d=dif(z)@b.mlp.down_proj.weight.T
    length=norm(d[:,0,1])
    mat=frame(cpu(G[:,0]).astype(float),cpu(d[:,0]).astype(float))
    geom=geometry(mat);vectors=geom['coef']@mat
    r=np.random.default_rng(4727).normal(size=(250,s.H,4))
    rand=np.linalg.qr(r)[0].transpose(0,2,1)
    vectors=np.concatenate([vectors,rand],1)
    audit['unit']=float(abs(np.linalg.norm(vectors,axis=-1)-1).max())
    audit['orth']=float(abs((vectors[:,:12:2]*vectors[:,1:12:2]).sum(-1)).max())
    np.savez(s.out/'source.npz',**geom,G=cpu(G[:,0]),d=cpu(d[:,0]),length=cpu(length))
    own=t.stack([d,-d],2);mid=pair(x)-own
    out=[mid]
    for w in vectors.transpose(1,0,2):
        y=(t.as_tensor(w,device='cuda',dtype=t.float32)*length)[:,None,None,None]
        out.extend([mid+y,mid-y])
    out.extend([mid+own,mid-own])
    return t.stack(out).flatten(1,4)
@t.no_grad()
def run(doc):
    D=doc['model']['blocks'];at=D-4
    x,p=runner.inputs([r['ids']for r in doc['rows']])
    N=2000;j=ar(N);pos=p[:N]
    work={};ko={};audit={};history=[];stages=[]
    def half(v):
        w=v.view(250,2,2,2,-1)
        return ((w-w.flip(2))*.5).view_as(v)
    for k in range(D):
        if k%4==0:check_write(R,9<<30)
        h=x[j,pos];history.append(cpu(last_score(h)))
        with s.layers(k)as(b,):
            if k<at:
                for chunk in x.split(32):chunk.copy_(b(chunk,position_embeddings=s.rot,use_cache=False))
                s.log('B'+str(k),int(52*(k+1)/at))
                continue
            z,a,kv=natural(b,x,p,ar(len(x))<N,k>at)
            a=a[:N];clean=x[j,pos]
            if k>at:
                step(b,kv,ab,pos)
                for key in list(work):
                    state=work[key].cuda()
                    step(b,kv,state,pos,('att'if k==at+1 else 'mlp')if key&(1<<(k-at-1))else 'own')
                    work[key]=state.cpu()
                    del state
                for part in v.split(9):step(b,kv,part,pos)
            else:
                v=inject(b,h,a,z[:N],clean,audit)
                for key in range(1,8):work[key]=v[:9].cpu()
            qa=h+a-half(a)
            aa=qa+b.mlp(b.post_attention_layernorm(qa))
            mm=clean-half(clean-(h+a))
            restored=h+a+b.mlp(b.post_attention_layernorm(h+a))
            audit['restore'+str(k)]=float((restored-clean).abs().max())
            ab=t.stack([aa,mm])if k==at else t.cat([ab,aa[None],mm[None]])
            stages.append(cpu(last_score(v)))
            del z,a,kv,qa,aa,mm,restored,h,clean
        t.cuda.empty_cache()
        s.log('B'+str(k),56+(k-at)*14)
    base=cpu(last_score(x[ar(len(x)),p]))
    joint=np.stack([stages[-1][:9]]+[cpu(last_score(work[i].cuda()))for i in range(1,8)])
    blocks=cpu(last_score(ab));arr=np.stack(stages)
    audit['rescue']=float(abs(arr[-1,-2]-base[:N]).max())
    audit['zero']=float(abs(joint[:,:, :][:,0]-joint[:1,0]).max())
    oldscore=np.load(old/s.tag/'stages.npy')[-1,0,:9].reshape(9,192,2,2,2,2,17)[:,:122,:,:,0].reshape(9,-1,17)
    audit['old']=float(abs(arr[-1,:9,:976]-oldscore).max())
    write(s.out/'audit.json',audit)
    for key,y in dict(stages=arr,joint=joint,base=base,ablation=blocks,lens=np.stack(history+[base[:N]])).items():
        assert np.isfinite(y).all()
        np.save(s.out/(key+'.npy'),y)
    assert all(vv<(.001 if key in ['unit','orth'] else .01 if key=='old'else .005)for key,vv in audit.items()),audit
def main(tag):
    check_write(R,10<<30)

    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4727);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4727,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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

