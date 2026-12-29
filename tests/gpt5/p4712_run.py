"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4712_predict import *
from p4703_run import step
import importlib,gc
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
        t.manual_seed(4712);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4712,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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

def span(n,begin,size):
    a=(s.W+begin+ar(size))[None].expand(n,-1)
    return a,ar(s.W)[None,None,None,:]<=a[:,None,:,None],tuple(v[0,a]for v in s.rot)

def observe(block,x,kv,out,err):
    # Exact local change in the projected output when replacing one rotated key.
    att=block.self_attn
    net=importlib.import_module(att.__module__)
    h=x[:,-10:]
    n=len(x);p=ar(n);pos,mask,rot=span(n,-10,10)
    q=att.q_proj(block.input_layernorm(h)).view(n,10,-1,att.head_dim)
    if hasattr(att,'q_norm'):q=att.q_norm(q)
    q=q.transpose(1,2)
    q=net.apply_rotary_pos_emb(q,q,*rot)[0]
    def expand(v):return v.repeat_interleave(att.num_key_value_groups,1)
    key,val=kv
    k=key[:,:,-11];dk=k[p^8]-k
    score=((q@expand(key).transpose(2,3))*att.scaling).masked_fill(~mask,-t.inf)
    raw=score[:,:,:,-11].clone()
    delta=(q*expand(dk)[:,:,None]).sum(-1)*att.scaling
    score[:,:,:,-11]=-t.inf
    L=score.logsumexp(-1)
    avg=score.softmax(-1)@expand(val)
    prob=(raw-L).sigmoid();dp=(raw+delta-L).sigmoid()-prob
    gap=expand(val[:,:,-11])[:,:,None]-avg
    def proj(y):return att.o_proj(y.transpose(1,2).flatten(2))
    base=proj(avg+prob[...,None]*gap)
    check(err,'attn',(base-out)/(1+out.abs()))
    dw=proj(dp[...,None]*gap)
    score[:,:,:,-11]=raw+delta
    check(err,'local',(base+dw-proj(score.softmax(-1)@expand(val)))/(1+base.abs()))
    signed=(dw*t.nn.functional.normalize(h,dim=-1)).sum(-1)
    return {name:array(a.contiguous()) for name,a in dict(K=dk.flatten(1),S=delta,P=dp,W=dw.norm(dim=-1),signed=signed,
                    p=prob,logit=raw,bg=L,gap=gap.norm(dim=-1)).items()}

def natural(block,x,err=None):
    store=[];fields=[]
    for start in range(0,len(x),64):
        h=x[start:start+64];cache=Cache()
        val=[]
        hook=block.self_attn.register_forward_hook(lambda mod,args,out:val.append(out[0][:,-10:].clone())) if err is not None else None
        try:z=block(h,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
        finally:
            if hook:hook.remove()
        if err is not None:fields.append(observe(block,h,cache.full,val[0],err))
        h.copy_(z)
        store.append(cache.full)
    if fields:fields={a:np.concatenate([b[a]for b in fields]) for a in fields[0]}
    return tuple(t.cat(c) for c in zip(*store)),fields

def cue_step(block,kv,z,kind):
    # Replay one cue position against the original prefix except for the specified source.
    n=len(z);ix=ar(n);c=span(n,-11,1);a=c[0]
    if kind=='marker':
        loc=(s.W-49+ar(1))[None].expand(n,-1)
        step(block,kv,ix,z,c,(loc,a),'both')
    else:step(block,kv,ix,z,c,(a,a),'none')

def suffix(block,kv,z,idx,key=None,val=None,freeze=None,record=False):
    n=len(z);at=span(n,-10,10);buf=[]
    # K/V at the cue are outside the regenerated suffix.
    from p4692_run import Prefix
    for start in range(0,n,128):
        sl=slice(start,start+128);i=idx[sl];h=z[sl]
        k,v=kv[0][i],kv[1][i]
        if key is not None:k[:,:,-11]=key[sl]
        if val is not None:v[:,:,-11]=val[sl]
        a,mask,rot=at;cache=Prefix((k,v),ar(len(i)),a[sl])
        def hook(mod,args,out):
            if record:buf.append(out.clone())
            if freeze is not None:return freeze[sl]
        obj=block.self_attn.q_proj.register_forward_hook(hook) if (record or freeze is not None) else None
        try:h.copy_(block(h,position_embeddings=tuple(vv[sl]for vv in rot),attention_mask=mask[sl],past_key_values=cache,use_cache=False))
        finally:
            if obj:obj.remove()
    if record:return t.cat(buf)

def unit(d):return t.nn.functional.normalize(d.flatten(1),dim=-1).view_as(d)
def rms(v):return v.flatten(1).norm(dim=-1)
def align(d,ref):
    return t.stack([rms(d),rms(ref),(d*ref).flatten(1).sum(-1)],-1)

def late(x,tag,err,train,cues=None,bridge=None):
    n=len(x);ii=ar(n);subset=ii[(ii&4)>0];m=len(subset)
    base=x[:,-10:].clone();ha=base.clone();ha[:,:6]=base[ii^1,:6]
    paths=dict(B=base,H=ha,V=base.clone())
    # Full and crossed group-marker state interventions on competition rows.
    keys=['swap','clamp','mid','same','lex','frame','joint','noise','from8','from14','mark']
    aux={} if train else {k+l:paths[l][subset]for k in keys for l in 'HV'}
    if not train:
        aux['swapB']=base[subset]
        aux['backH']=ha[subset];aux['backV']=base[subset]
    field=[];traces=[]
    depth=describe(tag)['blocks']
    for k in range(14,depth):
        if k%4==0:check_write(R,6<<30)
        with s.layers(k)as(block,):
            active=k<26
            kv,meas=natural(block,x,err if active else None)
            if active:field.append(meas)
            v=kv[1][:,:,-11];b=kv[0][:,:,-11]
            # Restore native K explicitly after the midpoint operation as a positive control.
            suffix(block,kv,paths['B'],ii)
            q={}
            for l in 'HV':
                q[l]=suffix(block,kv,paths[l],ii,val=v[ii^1] if l=='V'else None,record=active and not train)
            if not train:
                if active:
                    kb=natural(block,bridge)[0][0][:,:,-11]
                    d=b[subset^8]-b[subset];a=b[subset];half=a+d*.5
                    # donor index in the compressed 16-row-per-group panel
                    j=ar(m)
                    ds=d[(j+20*16)%m];dl=d[j^16]
                    df=kb[j^4]-kb
                    dj=df[((j+20*16)%m)^16]
                    rand=d[:,:,t.randperm(d.shape[-1],device=x.device)]
                    def rescue(z):return half-.5*unit(z)*rms(d)[:,None,None]
                    variants=dict(swap=a+d,clamp=a+d,mid=half,same=rescue(ds),lex=rescue(dl),
                                  frame=rescue(df),joint=rescue(dj),noise=rescue(rand),back=half-d*.5)
                    info=[align(e,d) for e in (ds,dl,df,dj,rand)]
                    for label,z in cues.items():
                        att=block.self_attn
                        h=att.k_proj(block.input_layernorm(z)).view(n,1,-1,att.head_dim)
                        if hasattr(att,'k_norm'):h=att.k_norm(h)
                        h=h.transpose(1,2)
                        kk=importlib.import_module(att.__module__).apply_rotary_pos_emb(h,h,*span(n,-11,1)[2])[0][:,:,0]
                        info.append(align(kk[subset]-a,d))
                        variants[label]=kk[subset]
                        cue_step(block,kv,z,'marker' if label=='mark' else 'native')
                    traces.append(array(t.stack(info,1)))
                    for name in ['same','lex','frame','joint','noise']:
                        check(err,'matched',(rms(variants[name]-half)-.5*rms(d))/(1+rms(d)))
                for name,z in aux.items():
                    l=name[-1];key=name[:-1]
                    suffix(block,kv,z,subset,key=variants[key]if active else None,
                           val=v[subset^1]if l=='V'else None,
                           freeze=q[l][subset]if key=='clamp' and active else None)
            del kv,v,b,q
        s.log(('train' if train else 'test')+' B'+str(k),int((22 if train else 40)+(16 if train else 59)*(k-13)/(depth-14)))
    out={l:array(last_score(h[:,-1])) for l,h in paths.items()}
    check(err,'replay',out['B']-array(last_score(x[:,-1])))
    out['route']=out['H']-out['V']
    src={name:np.stack([mat[name]for mat in field],1) for name in field[0]}
    if not train:
        extra={l:array(last_score(h[:,-1]))for l,h in aux.items()}
        for l in 'HV':check(err,'back',extra['back'+l]-out[l][array(subset).astype(int)])
        np.savez(s.out/'arms.npz',**extra,trace=np.stack(traces,1))
    np.savez(s.out/('train_source.npz'if train else 'test_source.npz'),**{key:src.pop(key)for key in ['p','logit','bg','gap']})
    out.update(src)
    assert all(np.isfinite(v).all()for v in out.values())
    return out

@t.no_grad()
def run(doc,tag,err):
    cal,cp=runner.inputs([r['ids']for r in doc['cal']]);rot=s.rot
    x,p=runner.inputs([r['ids']for r in doc['rows']+doc['bridge']])
    assert len(x)==FIT+N+N//2 and (p==s.W-1).all()
    ii=ar(N);kernels={};cues={}
    for k in range(14):
        if k in (0,8):kernels.update(maps(x,k))
        if k==8:
            raw=x[FIT:FIT+N,-11:-10]
            cues={'from8':raw[ii^8],'mark':raw.clone()}
        with s.layers(k)as(block,):
            if k>=8:
                kv=natural(block,x)[0]
                for label,z in cues.items():
                    cue_step(block,tuple(v[FIT:FIT+N] for v in kv),z,'marker' if label=='mark' else 'native')
                del kv
            else:
                for part in x.split(64):part.copy_(block(part,position_embeddings=s.rot,use_cache=False))
        s.log('early B'+str(k),int(21*(k+1)/14))
    kernels.update(maps(x,14))
    cues['from14']=x[FIT:FIT+N,-11:-10][ii^8]
    train=late(x[:FIT],tag,err,True)
    seal_predict(kernels,train,s.out)
    s.log('predictions sealed',39)
    del kernels,train
    result=late(x[FIT:FIT+N],tag,err,False,cues,x[FIT+N:])
    np.savez(s.out/'test.npz',**result)
    del x,result
    for k in range(describe(tag)['blocks']):
        with s.layers(k)as(block,):
            for part in cal.split(128):part.copy_(block(part,position_embeddings=rot,use_cache=False))
    np.save(s.out/'single.npy',array(s.score(cal,cp)))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
