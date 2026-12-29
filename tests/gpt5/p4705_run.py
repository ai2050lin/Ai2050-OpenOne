"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4705_panel import *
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
        t.manual_seed(4705);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4705,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            s.init_scores()
            checkers={}
            run(doc['rows'][:512],'train',checkers,0,32)
            freeze(tag,s.out,doc)
            s.log('forecast_locked',32)
            run(doc['rows'][512:],'test',checkers,32,32)
            run(doc['three'],'three',checkers,64,35)
            write(s.out/'audit.json',checkers)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise

from p4703_run import step,energy
import importlib

from p4705_predict import freeze
def roi(block,x,kv,nam,slot,orig,errors,mids,st,tri):
    att=block.self_attn
    a=ar(len(x));alt=(a//3)*3+(a+1)%3 if tri else a^1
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
        return project(w[...,:nam.size(1)]@expand(v)+w[...,nam.size(1):]*u)

    base=mix(S,L,U)
    check(errors,'attn',(base-orig)/(1+orig.abs()))
    if tri:
        # Destination slot i receives source i+1. With K only, selected content moves the other way.
        turn=rotate(kn.roll(-2,1),nam)
        plus=vn.roll(-2,2);minus=vn.roll(2,2)
        pre=scores(q,turn)
        post=S.roll(-2,-1)
        moved={'V':mix(S,L,U,plus),'inv':mix(S,L,U,minus),
           'K':mix(pre,L,U),'KV':mix(pre,L,U,plus),
           'postPair':mix(post,L,U,plus),'postK':mix(post,L,U)}
        check(errors,'trivialPair',(moved['postPair']-base)/(1+base.abs()))
        check(errors,'trivialK',(moved['postK']-moved['inv'])/(1+moved['inv'].abs()))
    else:
        moved={'S':mix(S[alt],L,U),'U':mix(S,L,U[alt])}
    for code in mids:
        v=moved[code]
        h=mids[code][st:st+len(x)]
        if hasattr(block,'post_self_attn_layernorm'):v=block.post_self_attn_layernorm(v)
        h.add_(v)
        m=block.mlp(block.post_attention_layernorm(h))
        if hasattr(block,'post_mlp_layernorm'):m=block.post_mlp_layernorm(m)
        h.add_(m)

def norm6(y):return y.flatten(1).norm(dim=-1)
def equal(y,l,errors):
    v=y*(l/norm6(y).clamp_min(1e-15))[:,None,None,None]
    check(errors,'matched',(norm6(v)-l)/(l+1e-8))
    return v
def binary(base,pending,alt,errors,k):
    raw={key:v-base for key,v in pending.items()}
    dS,dU=raw['S'],raw['U']
    length=t.minimum(norm6(dS),norm6(dU))
    raw['W']=dS.roll(-16,0)
    for z in ('R','T'):raw[z]=t.randn_like(base)
    scale={k:equal(y,length,errors)for k,y in raw.items()}
    stats=t.stack([norm6(dS),norm6(dU),length,norm6(alt-base),
                   (dS*dU).flatten(1).sum(1),norm6(scale['S']),norm6(scale['U'])],1)
    values=dict(base=base,goal=alt)
    for code,d in scale.items():
        for j,h in [(1,.1),(2,.25)][:2 if code in ['S','U']else 1]:
            for sign,a in [('p',1),('m',-1)]:values[code+sign+str(j)]=base+a*h*d
    return values,stats

@t.no_grad()
def run(rows,track,errors,begin,span):
    tri=track=='three';n=len(rows)
    x,p=runner.inputs([r['ids']for r in rows])
    ii=ar(n)
    if tri:
        assert n==1152
        nm=gpu([r['loc'] for r in rows])
        nm=(nm[:,:,None]+ar(2)).flatten(1)
        alt=ii//3*3+(ii+1)%3
        rev=ii//3*3+(ii+2)%3
        modes=['V','inv','K','KV','postK','postPair']
        plans=modes+['base','goal','back']
    else:
        assert n==512
        nm=t.cat([gpu([r[name]for r in rows])[:,None]+ar(2)for name in ('lo','reflo')],1)
        alt=ii^1
        modes=['S','U']
        plans=['base','goal']+[k+a+j for k in 'SUWRT'for a in 'pm'for j in ('12'if k in 'SU'else '1')]
    slot=p[:,None]-9+ar(6);last=p[:,None]-3+ar(4)
    pos=nm[:,:2],slot
    tail=last,ar(s.W)[None,None,None,:]<=last[:,None,:,None],tuple(v[0,last]for v in s.rot)
    mids={a:x[ii[:,None],slot]for a in modes}
    depth=len(s.net.model.layers)
    assert depth==describe(s.tag)['blocks']
    trace=[]
    s.log(track,begin)
    for k in range(depth):
        if k%8==0:check_write(R,3<<30)
        if k==14:out={key:x[ii[:,None],last]for key in plans}
        with s.layers(k)as(block,):
            att=block.self_attn
            assert att.o_proj.bias is None
            if k>=14:
                pending={code:att.v_proj(block.input_layernorm(h)).view(n,6,-1,att.head_dim)for code,h in mids.items()}
            mem=[]
            batch=96 if tri else 64
            for st in range(0,n,batch):
                sl=slice(st,st+batch);part=x[sl];cache=Cache()
                z=[]
                handle=att.register_forward_hook(lambda mod,args,out:z.append(out[0][:,-10:-4].clone()))
                try:new=block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                finally:handle.remove()
                mem.append(cache.full)
                roi(block,part,cache.full,nm[sl],slot[sl],z[0],errors,mids,st,tri)
                part.copy_(new)
            kv=tuple(t.cat(v)for v in zip(*mem))
            del mem,cache
            if k>=14:
                base=kv[1].transpose(1,2)[ii[:,None],slot]
                if tri:
                    vals=dict(pending,base=base,goal=base[alt],back=base[rev])
                else:
                    vals,stats=binary(base,pending,base[alt],errors,k)
                    trace.append(array(stats))
                for code in plans:step(block,kv,ii,out[code],tail,pos,'none',vals[code])
                del pending,vals
            del kv
        if k%2==1:s.log(track+' B'+str(k),begin+int(span*(k+1)/depth))
    data={a:array(last_score(h[:,-1]))for a,h in out.items()}
    data['natural']=array(s.score(x,p))
    check(errors,'base',data['base']-data['natural'])
    if not tri:
        prev=np.load(prev04/s.tag[0]/'arms.npz')
        ids=np.array([r['index']for r in rows])
        check(errors,'old',data['natural']-prev['natural'][ids])
        data['trace']=np.stack(trace)
        if track=='test':
            check(errors,'oldGoal',data['goal']-prev['target'][ids-1024])
            prevT=np.load(prev04/s.tag[0]/'trace.npz')['energy']
            for j,code in enumerate(['F100','F001']):
                col=read(prev04/s.tag[0]/'audit.json')['arms'].index(code)
                oldv=np.sqrt(prevT[:,ids-1024,col,0])
                check(errors,'old'+code,(data['trace'][:,:,j]-oldv)/(1+oldv))
    else:
        check(errors,'postReplay',data['postPair']-data['base'])
        check(errors,'postReverse',data['postK']-data['inv'])
    assert all(np.isfinite(v).all()for v in data.values())
    np.savez(s.out/f'{track}.npz',**data)

if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
