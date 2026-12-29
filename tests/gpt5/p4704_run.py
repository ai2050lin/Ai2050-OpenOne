"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4704_panel import *
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'seal.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4704);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4704,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            run(doc)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise

from p4703_run import step,energy
import importlib
arms=['F'+format(i,'03b')for i in range(8)]+['X'+format(i,'03b')for i in range(8) if i%4]+['Qall','bgK','bgV']
def features(x,k,ix,other,names,start):
    # Per-position cosine Gram. Feature extraction has no access to any later layer.
    p=t.cat((names,(start-1)[:,None],start[:,None]+ar(6)),1)
    g=[]
    for j in range(11):
        z=x[ix,p[:,j]].float()
        u=t.nn.functional.normalize(z)
        g.append(array(u@u.T))
    np.save(s.out/f'gram{k}.npy',np.stack(g))
def roi(block,x,kv,rows,nam,slot,orig,errors,mids,st,layer):
    att=block.self_attn
    a=ar(len(x));alt=a^1
    rr=a[:,None]
    net=importlib.import_module(att.__module__)
    def shape(y):
        return y.view(len(x),y.shape[1],-1,att.head_dim)
    def expand(v):
        return v.repeat_interleave(att.num_key_value_groups,dim=1)
    z=block.input_layernorm(x[rr,slot])
    q=shape(att.q_proj(z))
    kn=shape(att.k_proj(block.input_layernorm(x[rr,nam])))
    if hasattr(att,'q_norm'):q,kn=att.q_norm(q),att.k_norm(kn)
    def rotate(z,p):
        z=z.transpose(1,2)
        return net.apply_rotary_pos_emb(z,z,*(v[0,p] for v in s.rot))[0]
    q=rotate(q,slot)
    key,value=kv
    def at(v):return v.transpose(1,2)[rr,nam].transpose(1,2)
    keyn=at(key)
    vn=at(value)
    check(errors,'preCueK',keyn-keyn[alt])
    check(errors,'preCueV',vn-vn[alt])
    check(errors,'RoPE',(rotate(kn,nam)-keyn)/(1+keyn.abs()))
    def scores(query,k):return (query@expand(k).transpose(-1,-2))*att.scaling
    mask=ar(s.W)[None,None,:]<=slot[:,:,None]
    mask&=~(ar(s.W)[None,None,:]==nam[:,:,None]).any(1,keepdim=True)
    def background(query,k,v):
        logits=scores(query,k).masked_fill(~mask[:,None],-t.inf)
        return logits.logsumexp(-1,keepdim=True),logits.softmax(-1)@expand(v)
    L,U=background(q,key,value)
    S=scores(q,keyn)
    def project(v):return att.o_proj(v.transpose(1,2).flatten(2))
    def mix(score,l,u,v=vn):
        w=t.cat([score,l],-1).softmax(-1)
        return project(w[...,:4]@expand(v)+w[...,4:]*u)
    w=t.cat([S,L],-1).softmax(-1)
    def source(start):
        r=slice(start,start+2)
        return project(w[...,r]@expand(vn[:,:,r]))
    wa=source(0);wb=source(2)
    base=mix(S,L,U)
    check(errors,'attn',(base-orig)/(1+orig.abs()))
    def strength(y):return y.norm(dim=-1)
    obs=t.stack([strength(wa),strength(wb),strength(wa+wb),
        strength(wa[alt]-wa),strength(wb[alt]-wb),strength(base[alt]-base),
        w[...,:2].sum(-1).mean(1),w[...,2:4].sum(-1).mean(1),
        strength(value.transpose(1,2)[rr,slot].flatten(2)-value.transpose(1,2)[alt[:,None],slot].flatten(2))],-1)
    if st<1024:return obs,None
    # Freeze normalized mixture, recompute MLP and residual stream for every arm.
    switch=scores(q,rotate(kn.roll(2,1),nam))
    moved=vn.roll(2,2)
    lq,uq=background(q[alt],key,value)
    lk,uk=background(q,key[alt],value)
    lv,uv=background(q,key,value[alt])
    def get(code):
        if code=='Qall':return mix(S[alt],lq,uq)
        if code=='bgK':return mix(S,lk,uk)
        if code=='bgV':return mix(S,lv,uv)
        h,i,j=map(int,code[1:])
        if code[0]=='F':return mix(S[alt]if h else S,L[alt]if i else L,U[alt]if j else U)
        y=switch if i else S
        return mix(y[alt]if h else y,L,U,moved if j else vn)
    norms=[]
    sl=slice(st-1024,st-1024+len(x))
    for code in arms:
        v=get(code)
        h=mids[code][sl]
        if hasattr(block,'post_self_attn_layernorm'):v=block.post_self_attn_layernorm(v)
        h.add_(v)
        m=block.mlp(block.post_attention_layernorm(h))
        if hasattr(block,'post_mlp_layernorm'):m=block.post_mlp_layernorm(m)
        h.add_(m)
        norms.append(strength(v))
    return obs,t.stack(norms,2)

@t.no_grad()
def run(doc):
    rows=doc['rows'];n=len(rows);assert n==2048
    s.init_scores()
    x,p=runner.inputs([r['ids'] for r in rows])
    ii=ar(n);rec=ii[1024:];alt=rec^1
    nm=t.cat([gpu([r[k]for r in rows])[:,None]+ar(2)for k in ('lo','reflo')],1)
    slot=p[:,None]-9+ar(6);last=p[rec,None]-3+ar(4)
    pos=nm[rec,:2],slot[rec]
    tail=last,ar(s.W)[None,None,None,:]<=last[:,None,:,None],tuple(v[0,last]for v in s.rot)
    mids={a:x[rec[:,None],slot[rec]]for a in arms}
    dep=len(s.net.model.layers);errors={}
    assert dep==describe(s.tag)['blocks']
    trace=[];effects=[];norms=[]
    s.log('start',1)
    for k in range(dep):
        if k in [0,8,14,24,32]:
            check_write(R,4<<30)
            if k<=14:features(x,k,ii,ii^1,nm,p-9)
        if k==14:out={key:x[rec[:,None],last]for key in arms+['target']}
        with s.layers(k)as(block,):
            att=block.self_attn
            assert att.o_proj.bias is None
            if k>=14:
                pending={code:att.v_proj(block.input_layernorm(h)).view(len(h),6,-1,att.head_dim)for code,h in mids.items()}
            obs=[];measure=[];mem=[]
            for st in range(0,n,64):
                sl=slice(st,st+64)
                part=x[sl];cache=Cache()
                z=[]
                handle=att.register_forward_hook(lambda mod,args,out:z.append(out[0][:,-10:-4].clone()))
                try:new=block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                finally:handle.remove()
                mem.append(cache.full)
                v,eff=roi(block,part,cache.full,rows,nm[sl],slot[sl],z[0],errors,mids,st,k)
                obs.append(v)
                if eff is not None:measure.append(eff)
                part.copy_(new)
            kv=tuple(t.cat(v) for v in zip(*mem))
            del mem,cache
            trace.append(array(t.cat(obs)));norms.append(array(t.cat(measure)))
            for key,index in [('F000',rec),('F111',alt)]:
                ref=x[index[:,None],slot[index]]
                check(errors,key,(mids[key]-ref)/(1+ref.abs()))
            # At Bk, V comes from the state BEFORE this block. Read newly formed V at B(k+1).
            if k>=14:
                base=kv[1].transpose(1,2)[rec[:,None],slot[rec]]
                val=kv[1].transpose(1,2)[alt[:,None],slot[alt]]
                d=val-base
                measures=[]
                for code in arms+['target']:
                    value=val if code=='target' else pending[code]
                    delta=value-base
                    measures.append(t.stack([energy(delta),energy(delta-d),energy(d)],-1))
                    step(block,kv,rec,out[code],tail,pos,'none',value)
                effects.append(array(t.stack(measures,1)))
                del pending
            del kv
        # Use next block's own V projection at entry (computed at loop top).
        s.log('B'+str(k),int(1+96*(k+1)/dep))
    data={a:array(last_score(h[:,-1]))for a,h in out.items()}
    data['natural']=array(s.score(x,p))
    check(errors,'base',data['F000']-data['natural'][1024:])
    check(errors,'target',data['F111']-data['target'])
    check(errors,'prior',data['natural'][:1024]-np.load(prev02/s.tag[0]/'arms.npz')['base'][:2048:2])
    assert all(np.isfinite(u).all()for u in data.values())
    np.savez(s.out/'arms.npz',**data)
    np.savez(s.out/'trace.npz',obs=trace,energy=effects,norm=norms)
    write(s.out/'audit.json',dict(errors=errors,arms=arms,n=n))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
