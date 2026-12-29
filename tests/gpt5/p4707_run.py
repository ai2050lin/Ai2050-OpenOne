"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4707_math import *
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
        t.manual_seed(4707);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4707,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
def make_probe(train,x,labels,nclass,errors):
    # x is the natural six-token field, raw FP32. Project the concatenated unit-normalized rows.
    z=unit(train).double().flatten(1)/(6**.5)
    mu=z.mean(0)
    y=t.nn.functional.one_hot(gpu(labels),nclass).double()
    z=z-mu;gram=z@z.T
    alpha=t.linalg.solve(gram+.05*t.eye(len(z),device=z.device,dtype=z.dtype),y-y.mean(0))
    w=z.T@alpha
    basis=t.linalg.qr(w[:,1:]-w[:,:1],mode='reduced')[0]
    cent=(y.T@z@basis)/y.sum(0)[:,None]
    def encode(h):return unit(h).double().flatten(1)/(6**.5)-mu
    h=encode(x)
    a=h@basis
    logits=h@w
    chosen=logits.argmax(1)
    def raw(p):return ((p@basis.T)*(6**.5)).float().view_as(x)*mag(x)
    erase=raw(a)
    avg=raw(cent[chosen])
    other=raw(cent[(chosen+1)%nclass])
    other=unit(other)*mag(avg)
    rand=unit(t.randn_like(x))*mag(erase)
    drop=x-erase
    shifts=dict(drop=drop,rescue=drop+avg,wrong=drop+other,flip=x-2*erase,noise=x+rand,twice=x+2*rand)
    check(errors,'span',((h-a@basis.T)@w))
    check(errors,'normRand',(mag(rand)-mag(erase))/(1+mag(erase)))
    check(errors,'normOther',(mag(other)-mag(avg))/(1+mag(avg)))
    check(errors,'refill',(drop+erase-x)/(1+x.abs()))
    def arr(z):return z.detach().cpu().numpy()
    save=dict(mu=arr(mu),w=arr(w),basis=arr(basis),cent=arr(cent),score=arr(logits),a=arr(a),
         dropRatio=arr(mag(erase)/mag(x)),amp=arr(mag(erase)))
    for key,v in shifts.items():save[key]=arr(encode(v)@w)
    return shifts,save
def form(x,doc,tag,k,errors):
    hs=x[:,-10:-4]
    # natural rows ordered binary, three, binary fit, three fit, gain fit
    blab=[int(r['ids'][-11]!=r['ids'][min(r['lo'],r['reflo'])-4])for r in doc['train']]
    tlab=[v['slot']for v in doc['tr3']]
    b,ss=make_probe(hs[1216:1728],hs[:256],blab,2,errors)
    c,tt=make_probe(hs[1728:2016],hs[256:1216],tlab,3,errors)
    # Pure binary transfer without fitting a third axis: test first vs last on the triads.
    tt['binary']=(unit(hs[256:1216]).double().flatten(1)/(6**.5)).cpu().numpy()@ss['w']-(ss['mu']@ss['w'])
    for name,v in [('binary',ss),('three',tt)]:np.savez(s.out/f'{name}{k}.npz',**v)
    swap=t.cat([ar(256)^1,256+ar(960)//3*3+(ar(960)+1)%3])
    mixed={key:t.cat([b[key],c[key]])for key in b}
    mixed['whole']=hs[swap]
    return {str(k)+key:t.cat([v,x[:1216,-4:]],1)for key,v in mixed.items()}
def features(x,doc,k,errors):
    rows=doc['dyn']+doc['binary']
    ids=t.cat([ar(512)+2016,ar(256)])
    nm=t.cat([gpu([r[key]for r in rows])[:,None]+ar(2)for key in ('lo','reflo')],1)
    cue=ar(7)+s.W-11
    pos=t.cat([nm,cue[None].expand(len(ids),-1)],1)
    z=unit(x[ids[:,None],pos])
    z=t.cat([z,z[:,:2]-z[:,2:4]],1).transpose(0,1)
    grams=array(z[:,:512]@z.transpose(1,2))
    np.save(s.out/f'features{k}.npy',grams)
    # Confirm the P4706 aligned prefix. Recompute the P4706 selector only from the training rows.
    z0=unit(x[1216:1728,-10:-4]).transpose(0,1)
    gram=array(z0@z[5:11,:512,:].transpose(1,2))
    hist=np.load(prev06/s.tag[0]/f'g{k}.npy',mmap_mode='r')
    check(errors,'oldgram',gram-hist[5:11,:,512:])

@t.no_grad()
def run(doc,tag,errors):
    rows=doc['binary']+doc['three']+doc['train']+doc['tr3']+doc['dyn']
    assert len(rows)==2528
    x,p=runner.inputs([r['ids'] for r in rows])
    assert (p==s.W-1).all()
    depth=len(s.net.model.layers)
    nm=t.cat([gpu([r[key]for r in doc['binary']])[:,None]+ar(2)for key in ('lo','reflo')],1)
    ii=ar(1216)
    def span(n,w):
        l=(s.W-w+ar(w))[None].expand(n,-1)
        return l,ar(s.W)[None,None,None,:]<=l[:,None,:,None],tuple(v[0,l]for v in s.rot)
    full=span(1216,10);tail=span(256,4)
    six=full[0][:256,:6]
    mids={z:x[:256,-10:-4].clone() for z in 'SU'}
    paths={};trace=[]
    def progress(k):return int(1+92*(.55*min(k,8)+1.2*max(k-8,0))/(.55*8+1.2*(depth-8)))
    for k in range(depth):
        if k%5==0:check_write(R,3<<30)
        if k in (0,8,14):features(x,doc,k,errors)
        if k in (8,14):
            if k==14:
                early_grams(tag,s.out,doc)
                s.log('forecast_locked',progress(k))
                plans=['base','goal','Ap','Am','Bp','Bm']
                tails={name:x[:256,-4:].clone()for name in plans}
            paths.update(form(x,doc,tag,k,errors))
            if k==8:paths['replay']=x[:1216,-10:].clone()
            if k==14:x=x[:1216].clone()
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
                if k>=8 and lo<1216:mem.append(cache.full)
                part.copy_(new)
            if k<8:pass
            else:
                kv=tuple(t.cat(q)for q in zip(*mem))
                del mem,cache
                if k>=14:
                    base=kv[1][:256,:,-10:-4,:].transpose(1,2)
                    vals,tr=binary(base,pending,base[ar(256)^1],errors,k)
                    trace.append(array(tr))
                    for name in plans:step(block,kv,ii[:256],tails[name],tail,(nm,six),'none',vals[name])
                    del vals,pending
                for name,h in paths.items():step(block,kv,ii,h,full,(full[0],full[0]),'none')
                del kv
        s.log('B'+str(k),progress(k+1))
    data={name:array(last_score(h[:,-1]))for name,h in paths.items()}
    data['base']=array(s.score(x,p[:1216]))
    check(errors,'replay',data['base']-data['replay'])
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
