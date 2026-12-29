"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4708_predict import *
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
        t.manual_seed(4708);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4708,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            s.init_scores()
            checkers={}
            run(doc,tag,checkers)
            write(s.out/'audit.json',checkers)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise

from p4703_run import step
from p4705_run import roi
from p4706_run import binary

def unit(z):return t.nn.functional.normalize(z,dim=-1)
def mag(z):return z.norm(dim=-1,keepdim=True)

def build(h,tag,k,errors):
    new=[];log={}
    for name,part in [('binary',h[:256]),('three',h[256:])]:
        U=t.as_tensor(np.load(prev07/tag[0]/f'{name}{k}.npz')['basis'],device=h.device)
        alt=part[gpu(rotate(len(part)))]
        # Isometry: flatten after dividing each position by the receiver's length.
        sc=mag(part.double());delta=(alt.double()-part)/sc
        a=delta.flatten(1)@U
        proj=(a@U.T).view_as(delta)
        perp=delta-proj
        check(errors,'orth',perp.flatten(1)@U)
        check(errors,'pythagoras',(proj.square()+perp.square()-delta.square()).flatten(1).sum(1))
        p=(proj*sc).float();r=(perp*sc).float()
        full=part+p+r
        check(errors,'sum',(full-alt)/(1+alt.abs()))
        noise=unit(t.randn_like(p))*mag(p)
        noiseR=unit(t.randn_like(r))*mag(r)
        check(errors,'matched',(mag(noise)-mag(p))/(1+mag(p)))
        check(errors,'matchedR',(mag(noiseR)-mag(r))/(1+mag(r)))
        changes={'0':part,'P':part+p,'R':part+r,'F':full,'N':part+noise,'Z':part+noiseR,'direct':alt}
        for key,x in [('d',delta),('p',proj),('r',perp),('rawP',p),('rawR',r)]:
            log[name+key]=array(mag(x).squeeze(-1))
        log[name+'a']=array(a)
        new.append(changes)
    np.savez(s.out/f'geometry{k}.npz',**log)
    return {key:t.cat([q[key]for q in new])for key in new[0]}
@t.no_grad()
def run(doc,tag,errors):
    rows=doc['binary']+doc['near']+doc['dyn']+doc['old']+doc['exact']+doc['null']
    x,p=runner.inputs([r['ids']for r in rows])
    assert len(rows)==1664 and (p==s.W-1).all()
    ii=ar(544);depth=len(s.net.model.layers)
    nm=t.cat([gpu([r[key]for r in doc['binary']])[:,None]+ar(2)for key in ('lo','reflo')],1)
    def span(n,w):
        l=(s.W-w+ar(w))[None].expand(n,-1)
        return l,ar(s.W)[None,None,None,:]<=l[:,None,:,None],tuple(v[0,l]for v in s.rot)
    full=span(544,10);tail=span(256,4);six=full[0][:256,:6]
    masks={'o':full}
    for code,j in [('b',-11),('c',-12)]:
        mask=full[1].clone();mask[:,:,:,j]=False
        masks[code]=(full[0],mask,full[2])
    mids={z:x[:256,-10:-4].clone() for z in 'SU'}
    paths={};trace=[]
    def progress(k):return int(1+92*(.5*min(k,14)+1.25*max(k-14,0))/(.5*14+1.25*(depth-14)))
    for k in range(depth):
        if k%5==0:check_write(R,3<<30)
        if k in (0,8,14):kernels(x,doc,k,s.out)
        if k in (8,14):
            if k==14:
                forecast(doc,tag,s.out)
                s.log('forecast_locked',progress(k))
                plans=['base','goal','Ap','Am','Bp','Bm']
                tails={name:x[:256,-4:].clone()for name in plans}
                x=t.cat((x[:544],x[1088:]))
            init=build(x[:544,-10:-4],tag,k,errors)
            for condition in ('obc' if k==8 else 'obckvm'):
                for arm in (init if condition=='o'else '0PRF'):
                    paths[str(k)+condition+arm]=t.cat((init[arm],x[:544,-4:]),1)
            del init
        with s.layers(k)as(block,):
            att=block.self_attn
            if k>=14:
                pending={name:att.v_proj(block.input_layernorm(h)).view(256,6,-1,att.head_dim) for name,h in mids.items()}
            mem=[]
            for lo in range(0,len(x),64):
                sl=slice(lo,lo+64);part=x[sl]
                cache=Cache()
                if lo<256:
                    buf=[]
                    handle=att.register_forward_hook(lambda mod,args,out:buf.append(out[0][:,-10:-4].clone()))
                    try:new=block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                    finally:handle.remove()
                    roi(block,part,cache.full,nm[sl],six[sl],buf[0],errors,mids,lo,False)
                else:new=block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                if k>=8 and lo<544:mem.append(cache.full)
                part.copy_(new)
            if k<8:pass
            else:
                kv=tuple(t.cat(q)[:544] for q in zip(*mem))
                del mem,cache
                if k>=14:
                    base=kv[1][:256,:,-10:-4,:].transpose(1,2)
                    vals,tr=binary(base,pending,base[ar(256)^1],errors,k)
                    trace.append(array(tr))
                    for name in plans:step(block,kv,ii[:256],tails[name],tail,(nm,six),'none',vals[name])
                    del vals,pending

                def mean_cue(a):
                    b=a.clone()
                    for low,high,n in [(0,256,2),(256,544,3)]:
                        v=b[low:high,:,-11,:]
                        v.copy_(v.unflatten(0,(-1,n)).mean(1).repeat_interleave(n,dim=0))
                    return b
                if k>=14:
                    mk,mv=map(mean_cue,kv)
                    variants={'k':(mk,kv[1]),'v':(kv[0],mv),'m':(mk,mv)}
                for name,h in paths.items():
                    q=name.lstrip('0184')[0]
                    source=variants[q]if q in 'kvm'else kv
                    step(block,source,ii,h,masks.get(q,full),(full[0],full[0]),'none')
                if k>=14:del mk,mv,variants
                del kv,source
        s.log('B'+str(k),progress(k+1))
    data={name:array(last_score(h[:,-1]))for name,h in paths.items()}
    data['base']=array(s.score(x[:544],p[:544]))
    data['exact']=array(s.score(x[544:832],p[:288]));data['null']=array(s.score(x[832:],p[:288]))
    for k in ['8','14']:
        check(errors,'replay'+k,data['base']-data[k+'o0'])
        check(errors,'rebuild'+k,data[k+'oF']-data[k+'odirect'])
    dyn={name:array(last_score(h[:,-1]))for name,h in tails.items()}
    check(errors,'tail',dyn['base']-data['base'][:256])
    dyn['trace']=np.stack(trace)
    assert all(np.isfinite(v).all()for v in list(dyn.values())+list(data.values()))
    np.savez(s.out/'endpoints.npz',**data)
    np.savez(s.out/'dynamic.npz',**dyn)
    del paths,x,tails,h
    x,p=runner.inputs([r['ids']for r in doc['cal']])
    for k in range(depth):
        with s.layers(k)as(block,):
            x=block(x,position_embeddings=s.rot,use_cache=False)
        if k%8==0:s.log('cal B'+str(k),93+6*k//depth)
    np.save(s.out/'cal.npy',array(s.score(x,p)))

if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
