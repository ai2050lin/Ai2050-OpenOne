from p4726_retry import s,t,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,norm
from p4723_run import parts
from p4728_forecast import *
def save_features(x,p,k,rows):
    end=gpu([r['end']-1 for r in rows])
    lo=gpu([r['lo'] for r in rows])
    mask=((ar(s.W)>=lo[:,None])&(ar(s.W)<=end[:,None])).float()
    pool=(mask[:,None]@x).squeeze(1)/mask.sum(-1,keepdim=True)
    j=ar(len(x))
    np.savez(s.out/f'early{k}.npz',pool=cpu(pool),end=cpu(x[j,end]),tail=cpu(x[j,p]))
def half(x):
    y=x.view(-1,2,2,2,s.H)
    return ((y-y.flip(2))*.5).reshape_as(x)
def setup(b,h,a,z,clean,idx,fmt,audit):
    g,u=parts(b,h+a)
    def pr(v):return v[idx].reshape(512,2,2,2,-1)
    def diff(v):return (v[:,0,0]-v[:,0,1])*.5
    G=(diff(pr(g))*(pr(u)[:,0,0]+pr(u)[:,0,1])*.5)@b.mlp.down_proj.weight.T
    d=half((clean-(h+a))[idx])
    d0=diff(pr(z))@b.mlp.down_proj.weight.T
    l=norm(d0[:,1])
    w=frame(cpu(G).astype(float),cpu(d0).astype(float))
    raw=pr(clean);mid=raw-d.view_as(raw)
    audit['axis'+str(fmt)]=float(abs(np.linalg.norm(w,axis=-1)-1).max())
    audit['split'+str(fmt)]=float(norm(d0-d.view_as(raw)[:,0,0]).max()/l.max())
    np.savez(s.out/f'source{fmt}.npz',G=cpu(G),d=cpu(d0),length=cpu(l))
    v=t.empty((10,4096,s.H),device='cuda')
    v[0]=mid.view(-1,s.H)
    for i in range(4):
        dv=(gpu(w[:,i]).float()*l)[:,None,None,None]
        v[1+2*i]=(mid+dv).reshape(-1,s.H)
        v[2+2*i]=(mid-dv).reshape(-1,s.H)
    v[9]=v[0]+d
    return v
@t.no_grad()
def run(doc):
    D=doc['model']['blocks'];at=D-4
    rows=doc['rows']+doc['train']
    x,p=runner.inputs([r['ids']for r in rows])
    indices=gpu(doc['indices']).view(2,4096)
    N=4096; j=ar(N)
    audit={};active={};trace=[[],[]];lens=[]
    for k in range(D):
        if k%4==0:check_write(R,7<<30)
        if k in (0,8,14):save_features(x,p,k,rows)
        if k==14:
            fit(s.tag,doc,s.out);s.log('predictions sealed before B14',int(60*k/at))
            x=x[:N].clone();p=p[:N]
        h=x[j,p[:N]]
        lens.append(cpu(last_score(h)))
        with s.layers(k)as(b,):
            if k<at:
                for v in x.split(32):v.copy_(b(v,position_embeddings=s.rot,use_cache=False))
                del v,h
                s.log('B'+str(k),int(60*(k+1)/at))
                continue
            z,a,kv=natural(b,x,p,j<N,k>at)
            clean=x[j,p]
            if k==at:
                F=gpu(np.load(R/f'{s.tag}_fixed.npy')).float()
                global_v=t.empty((17,N,s.H),device='cuda');global_v[0]=clean
                for i,w in enumerate(F):global_v[1+2*i]=clean+w;global_v[2+2*i]=clean-w
                common=global_v.cpu();del global_v
            else:
                for v in common.split(6):
                    tmp=v.cuda();step(b,kv,tmp,p);v.copy_(tmp);del tmp
            for fmt,idx in enumerate(indices):
                pos=p[idx]
                if k==at:
                    v=setup(b,h,a,z,clean,idx,fmt,audit)
                else:
                    mem=tuple(g[idx]for g in kv)
                    v=active[fmt].cuda()
                    if k==D-2:
                        clamp=v[:9].clone()
                        step(b,mem,clamp,pos,'mlp')
                        active[fmt+2]=clamp.cpu();del clamp
                        ko=clean[idx]-half((clean-(h+a))[idx])
                        active[fmt+4]=ko[None].cpu();del ko
                    if k==D-1:
                        extra=t.cat([active[fmt+2],active[fmt+4]]).cuda()
                        step(b,mem,extra,pos)
                        np.save(s.out/f'off{fmt}.npy',cpu(last_score(extra)))
                        del extra
                    step(b,mem,v,pos)
                    del mem
                trace[fmt].append(cpu(last_score(v)))
                active[fmt]=v.cpu()
                del v
            del z,a,kv,clean,h
        t.cuda.empty_cache();s.log('B'+str(k),64+11*(k-at))
    base=cpu(last_score(x[j,p]))
    np.save(s.out/'base.npy',base)
    np.save(s.out/'lens.npy',np.stack(lens+[base]))
    ctrl=np.concatenate([cpu(last_score(m.cuda()))for m in common.split(4)])
    np.save(s.out/'common.npy',ctrl)
    audit['control']=float(abs(ctrl[0]-base).max())
    for fmt,idx in enumerate(indices):
        st=np.stack(trace[fmt]);np.save(s.out/f'stages{fmt}.npy',st)
        off=np.load(s.out/f'off{fmt}.npy')
        audit['restore'+str(fmt)]=float(abs(st[-1,9]-base[cpu(idx)]).max())
        audit['zero'+str(fmt)]=float(abs(off[0]-st[-1,0]).max())
        assert np.isfinite(st).all()and np.isfinite(off).all()
    write(s.out/'audit.json',audit)
    assert np.isfinite(ctrl).all()and max(audit.values())<.005,audit
def main(tag):
    check_write(R,10<<30)

    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4728);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4728,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
