"""Per-layer CUDA streaming. Hook the native MLP input to down_proj; suffix replay changes only terminal."""
from p4722_panel import *
from research_models import run_serial
from p4667_run import runner,s,t,ar,gpu,cpu,Cache
from p4668_run import last_score
import numpy as np,traceback,platform
def unit(a):return t.nn.functional.normalize(a,dim=-1)
def cos(a,b):return (unit(a)*unit(b)).sum(-1)
def arms22(block,z,clean,latent,alias,dev,k):
    # [pair, side, query, neuron], all contrasts use the same question position
    w=block.mlp.down_proj.weight
    weight=w.norm(dim=0)
    half=(z-z.flip(1))*.5
    ranking=half[dev].abs().mean((0,1))*weight
    active=z[dev].abs().mean((0,1,2))*weight
    groups=t.cat([ranking.topk(128,dim=-1).indices,active.topk(128).indices[None],
                  t.randperm(len(weight),device='cuda')[:128][None]])
    out=[clean.clone()];probes=[];lengths=[];audit=[]
    for a,g in enumerate(groups):
        val=half[...,g];mat=w[:,g].T
        sign=val@mat
        ko=clean-sign
        out.append(ko)
        lengths.append(cpu(sign.norm(dim=-1)))
        probes.append(cpu(z[...,g]))
        if a>=4:continue
        def fixed(d):return unit(d)*sign.norm(dim=-1,keepdim=True)
        transfer=fixed(sign[:,:,a:a+1])
        alt=alias[...,g]
        move=fixed(((alt-alt.flip(1))*.5)@mat)
        random=fixed(t.randn_like(sign[:,:,0:1]))
        # use an active comparison of the same down-projection subspace by permutation
        shuffled=fixed(val[...,t.randperm(len(g),device='cuda')]@mat)
        out.extend([ko+transfer,ko-transfer,ko+move,ko-move,ko+random,ko+shuffled])
        audit.append(float((sign.norm(dim=-1)-transfer.norm(dim=-1)).abs().max()/sign.norm(dim=-1).max()))
    np.savez(s.out/f'groups{k}.npz',ids=cpu(groups),strength=cpu(ranking),weights=cpu(weight),response=probes,lengths=lengths,check=audit)
    return t.stack(out).reshape(len(out),-1,s.H)
def history(x,p,j,idx,lo,hi):
    # full-coordinate name and terminal vectors; pool only actual name tokens
    h=x[j,p]
    items=idx[:,:,0].reshape(-1)
    m=((ar(s.W)>=lo[items,None])&(ar(s.W)<hi[items,None])).float()
    y=(m[:,None]@x[items]).squeeze(1)/m.sum(1,keepdim=True)
    return h,y
def trace(x):
    # cosine of within-genus differences for each question pair
    d=x[:,0]-x[:,1]
    return cpu(unit(d)@unit(d).transpose(1,2))
def replay(b,kv,v,pos):
    n=len(pos)
    for start in range(0,v.numel()//s.H,256):
        h=v.view(-1,s.H)[start:start+256]
        i=(start+ar(len(h)))%n;p=pos[i]
        mask=(ar(s.W)[None]<=p[:,None])[:,None,None]
        rot=tuple(a[0,p][:,None] for a in s.rot)
        h.copy_(b(h[:,None],position_embeddings=rot,past_key_values=Cache(kv,i,p),attention_mask=mask,use_cache=False)[:,0])
def natural(b,x,p,ix,save):
    zs=[];att=[];keys=[];vals=[]
    for start in range(0,len(x),32):
        h=x[start:start+32];j=ar(len(h));r=p[start:start+len(h)]
        ca=Cache()
        hooks=[b.mlp.down_proj.register_forward_pre_hook(lambda m,a:zs.append(a[0][j,r])),
               b.self_attn.o_proj.register_forward_hook(lambda m,a,o:att.append(o[j,r]))]
        try:h.copy_(b(h,position_embeddings=s.rot,past_key_values=ca if save else None,use_cache=False))
        finally:
            for hook in hooks:hook.remove()
        if save:
            select=ix[start:start+len(h)]
            keys.append(ca.full[0][select]);vals.append(ca.full[1][select])
    return t.cat(zs),t.cat(att),(t.cat(keys),t.cat(vals)) if save else None
@t.no_grad()
def run(doc):
    rows=doc['rows'];pairs=read(R/'pairs.json')
    dev=gpu([a['dev']for a in pairs])
    take=lambda r:r['h']==int(not pairs[r['pair']]['dev'])
    ids=[i for i,r in enumerate(rows)if r['form']=='latin' and take(r)]
    idx=gpu(ids).reshape(-1,2,4);ix=gpu([r['form']=='latin' and take(r)for r in rows])
    alt={(r['pair'],r['side'],r['k']):i for i,r in enumerate(rows)if r['form']=='alias' and take(r)}
    aid=gpu([alt.get((rows[i]['pair'],rows[i]['side'],rows[i]['k']),i)for i in ids]).view_as(idx)
    assert all(rows[i]['pair']==a//8 and rows[i]['side']==a//4%2 and rows[i]['k']==a%4 for a,i in enumerate(ids))
    lo,hi=[gpu([r[f]for r in rows])for f in ['lo','end']]
    x,p=runner.inputs([r['ids'] for r in rows]);j=ar(len(x));flat=idx.flatten()
    depth=doc['model']['blocks'];layers=[depth//2,round(depth*.85)]
    pos=p[flat];bank={};data={};verify=[];cosines=[];hcos=[];ratio=[]
    for k in range(depth+1):
        if k%4==0:check_write(R,14<<30)
        h,y=history(x,p,j,idx,lo,hi)
        ref=x[flat,hi[flat]-1].view(*idx.shape,-1)
        verify.append(float((ref-ref[:,:,:1]).abs().max()))
        hcos.append(trace(h[idx]))
        if k in [0,4,8,14,depth//2,layers[1],depth]:
            np.savez(s.out/f'h{k}.npz',name=cpu(y),last=cpu(h[idx]),alias=cpu(h[aid]))
        if k==depth:break
        with s.layers(k)as(b,):
            z,att,kv=natural(b,x,p,ix,bool(bank))
            mlp=x[j,p]-h-att
            cosines.append(np.stack([trace(v[idx]) for v in [att,z,mlp]]))
            ratio.append(cpu(t.stack([v[idx].norm(dim=-1) for v in (att,z,mlp)])))
            if k in layers:
                np.save(s.out/f'z{k}.npy',cpu(z[idx]))
            for v in bank.values():replay(b,kv,v,pos)
            if k in layers:
                bank[k]=arms22(b,z[idx],x[j,p][idx],flat,z[aid],dev,k)
            del z,att,kv,mlp
        s.log(f'B{k}',int(95*(k+1)/depth))
    data.update(base=cpu(last_score(h)),idx=cpu(idx),aid=cpu(aid),hs=hcos,branch=cosines,norms=ratio)
    err={}
    for k,v in bank.items():
        values=cpu(last_score(v)).reshape(len(v),*idx.shape,-1)
        data['scores'+str(k)]=values
        err[str(k)]=float(np.max(abs(values[0]-data['base'][data['idx']])))
    np.savez(s.out/'test.npz',**data)
    write(s.out/'audit.json',dict(replay=err,prefix=verify))
    assert max(verify)<.005 and max(err.values())<.005,(verify,err)
def main(tag):
    check_write(R,14<<30)
    for f,d in read(R/'seal.json').items():assert sha(ROOT/f)==d,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4722);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,start=time.strftime('%F %T'),seed=4722,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
