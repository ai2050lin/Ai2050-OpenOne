from p4712_run import *
from p4713_metric import *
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
        t.manual_seed(4713);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4713,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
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
parts=['layout','desc','noun','ask','items','all']
def groups_mask(w):
    j=ar(w)-(w-50)
    desc=(j%11==4);noun=(j%11==8)|(j%11==9)
    item=(j>=0)&(j<33)
    return dict(layout=item&~(desc|noun),desc=item&desc,noun=item&noun,ask=(j>=33)&(j<39),items=item,all=(j>=0)&(j<39))
def cuekey(block,z):
    att=block.self_attn
    a=att.k_proj(block.input_layernorm(z)).view(E,1,-1,att.head_dim)
    if hasattr(att,'k_norm'):a=att.k_norm(a)
    a=a.transpose(1,2)
    return importlib.import_module(att.__module__).apply_rotary_pos_emb(a,a,*span(E,-11,1)[2])[0][:,:,0]
def front(block,kv,cues,sel,err):
    masks=groups_mask(s.W)
    for name,z in cues.items():
        idx=masks[name]
        buf=tuple(a[sel]for a in kv)
        for a,b in zip(buf,kv):
            a[:,:,idx]=b[sel^2][:,:,idx]
            check(err,'mask',a[:,:,idx]-b[sel^2][:,:,idx])
        cue_step(block,buf,z,'native')
def ordinary(block,x):
    for z in x.split(64):
        z.copy_(block(z,position_embeddings=s.rot,use_cache=False))
def cal(doc,depth):
    rows=doc['names']+doc['dist']+doc['single']
    x,p=runner.inputs([r['ids']for r in rows])
    for k in range(depth):
        with s.layers(k)as(b,):ordinary(b,x)
        if k%5==0:s.log('control B'+str(k),84+int(15*(k+1)/depth))
    nm=np.repeat(doc['first'],8,axis=0)
    ids,ix=np.unique(nm,return_inverse=True)
    head=s.load('lm_head.weight',ids.tolist())
    scores=s.net.model.norm(x[ar(E),p[:E]])@head.T
    return dict(name=array(scores.gather(1,gpu(ix.reshape(E,3)))),dist=array(s.score(x[E:E*3],p[E:E*3])),single=array(s.score(x[E*3:],p[E*3:])))
@t.no_grad()
def run(doc,tag,err):
    t.manual_seed(4713)
    depth=describe(tag)['blocks']
    oldrows=read(prev/(tag+'.json'))['rows'][FIT:]
    oldid=np.stack([trainidx,trainidx^8],1).ravel()
    rows=[oldrows[i]for i in oldid]+doc['rows']+doc['extra']
    x,p=runner.inputs([a['ids']for a in rows])
    assert (p==s.W-1).all()
    sel=ar(E)*4
    fi=t.cat([ar(T*2),T*2+ar(E*2)*2,T*2+M+ar(E*6)])
    assert len(fi)==2*(T+4*E)
    # Keep source IDs in text order with the active counterfactual right after each receiver.
    for i in fi.cpu().tolist()[::2]:
        ii=i+1 if i<T*2 or i>=T*2+M else i+2
        assert sum(a!=b for a,b in zip(rows[i]['ids'],rows[ii]['ids']))==1
    grams={}
    for k in range(14):
        if k in (0,8):
            grams[str(k)]=np.stack([array(g) for g in pair_features(x[fi])])
        if k==8:
            cues={key:x[T*2+sel,-11:-10].clone()for key in parts}
        with s.layers(k)as(b,):
            if k<8:ordinary(b,x)
            else:
                kv=natural(b,x)[0]
                front(b,kv,cues,T*2+sel,err)
                del kv
        s.log('prefix B'+str(k),int(22*(k+1)/14))
    grams['14']=np.stack([array(g) for g in pair_features(x[fi])])
    guess=gpu(fit(tag,grams,s.out))
    s.log('forecasts sealed',24)
    del grams
    x=x[T*2:].clone()
    base=x[sel,-10:].clone()
    ha=base.clone();ha[:,:6]=x[sel^1,-10:-4]
    labels=['orig','mid','swap','back','noise','blind']+kinds+parts
    paths={key+l:(ha if l=='H'else base).clone()for key in labels for l in 'HV'}
    paths['origB']=base.clone()
    DK=[];tr=[];carry=[];r0=None
    for k in range(14,depth):
        if k%4==0:check_write(R,4<<30)
        if k==26:x=x[:M].clone()
        with s.layers(k)as(b,):
            kv=natural(b,x)[0]
            if k<=25:
                key=kv[0][:,:,-11]
                a=key[sel];d=key[sel^2]-a
                sources=t.cat([d,key[M+1::2]-key[M::2]],0)
                assert sources.shape[0]==4*E
                DK.append(array(sources.flatten(1)))
                mid=a+.5*d
                variants=dict(orig=a,mid=mid,swap=a+d,back=mid-.5*d,
                  noise=mid-.5*d[:,:,t.randperm(d.shape[-1],device=x.device)])
                donors=refer(ar(E))
                for j,idx in donors.items():
                    z=sources[idx]
                    variants[j]=mid-.5*(z if j=='raw'else unit(z)*rms(d)[:,None,None])
                    if j!='raw':check(err,'equal',(2*rms(variants[j]-mid)-rms(d))/(1+rms(d)))
                # No receiver or donor contrast length is used by this direction.
                variants['blind']=mid-.5*guess[donors['joint'],k-14].reshape_as(d)
                for name,z in cues.items():variants[name]=cuekey(b,z)
                tr.append(array(t.stack([align(variants[j]-a,d)for j in parts],1)))
                carry.append(array(t.stack([align(2*(mid-variants[j]),d) for j in kinds+['blind','noise']],1)))
                front(b,kv,cues,sel,err)
            for name,z in paths.items():
                suffix(b,kv,z,sel,key=variants[name[:-1]]if k<26 else None,
                     val=kv[1][sel^1,:,-11]if name[-1]=='V'else None)
            del kv
        s.log('paths B'+str(k),25+int(58*(k-13)/(depth-14)))
    out={j:array(last_score(z[:,-1])) for j,z in paths.items()}
    check(err,'native',out['origB']-array(last_score(x[sel,-1])))
    for l in 'HV':check(err,'recovery',out['back'+l]-out['orig'+l])
    out.update(native=array(last_score(x[:,-1])),D=np.stack(DK,1),trace=np.stack(tr,1),carry=np.stack(carry,1))
    del x,paths,cues
    out.update(cal(doc,depth))
    assert all(np.isfinite(v).all()for v in out.values())
    np.savez(s.out/'results.npz',**out)
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
