"""Supplementary gain replication. Recompute native prefixes, independent of the original scoring functions."""
from p4722_run import *
from pathlib import Path
from p4722_score import dev,test,diff,center,off,pairs
D=R/'gain'
def calibrate(tag):
    k=round(describe(tag)['blocks']*.85)
    v=np.load(R/tag/'test.npz')['scores'+str(k)][:,dev].astype(float)
    gain=np.eye(4)
    for a,b in itertools.permutations(range(4),2):
        lo,hi=ranges[b]
        i=1+a*7
        y=center(diff((v[0]-v[i])[:,:,b,lo:hi]))
        x=center(diff((v[i+1]-v[i])[:,:,b,lo:hi]))
        gain[a,b]=np.clip((x*y).sum()/np.sum(x*x),0,1)
    return gain
def build(b,z,h,G,coeff):
    out=[h]
    for a,g in enumerate(G[:4]):
        w=b.mlp.down_proj.weight[:,g].T
        u=z[...,g];dv=(u-u.flip(1))*.5@w
        L=dv.norm(dim=-1,keepdim=True)
        delta=unit(dv[:,:,a:a+1])*L
        ko=h-dv
        eta=coeff[a,:,None]
        random=unit(t.randn_like(delta[:,:,0:1]))*L
        out.extend([ko,ko+delta,ko+delta*.5,ko+eta*delta,ko-eta*delta,ko+eta*random])
    return t.stack(out).flatten(1,3)
@t.no_grad()
def run2(tag,doc,coeff):
    depth=doc['model']['blocks'];k=round(depth*.85)
    prev=np.load(R/tag/'test.npz');i=prev['idx'][test].ravel()
    seedgroup=np.load(R/tag/f'groups{k}.npz')['ids']
    x,p=runner.inputs([doc['rows'][j]['ids']for j in i])
    j=ar(len(i))
    for l in range(depth):
        with s.layers(l)as (b,):
            if l<k:
                for a in x.split(32):a.copy_(s.block(b,a))
            else:
                z,att,kv=natural(b,x,p,j>=0,l>k)
                if l==k:
                    state=build(b,z.reshape(-1,2,4,z.shape[-1]),x[j,p].reshape(-1,2,4,s.H),gpu(seedgroup),gpu(coeff.astype('float32')))
                else:replay(b,kv,state,p)
        s.log('gain B'+str(l),int(95*(l+1)/depth))
    y=cpu(last_score(state)).reshape(len(state),-1,2,4,17)
    ref=prev['scores'+str(k)][:,test]
    cal=[(0,0)]+[(1+a*6+j,1+a*7+j)for a in range(4)for j in range(2)]
    err=max(float(abs(y[u]-ref[q]).max())for u,q in cal)
    np.savez(s.out/'gain.npz',scores=y,coeff=coeff,idx=i)
    write(s.out/'audit.json',dict(error=err))
    assert err<.005,err
def main2(tag):
    check_write(D,2<<30)
    for f,d in read(D/'seal.json').items():assert sha(ROOT/f)==d
    assert (R/'llama/done.json').is_file()
    s.tag=tag;s.folder=MODELS[tag];s.out=D/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    coeff=calibrate(tag)
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(14722);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=14722,gain=coeff.tolist(),seal=sha(D/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run2(tag,doc,coeff)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f) for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
if __name__=='__main__':
    if sys.argv[1]=='seal':
        assert not (D/'seal.json').exists()
        files=[D/'protocol.md',R/'seal.json',*Path(__file__).parent.glob('p4722*.py')]
        write(D/'seal.json',{**read(R/'seal.json'),**{str(f.relative_to(ROOT)):sha(f)for f in files}})
    elif sys.argv[1]=='serial':run_serial(__file__)
    else:main2(sys.argv[1])
