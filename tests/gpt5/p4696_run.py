"""Three offline snapshots. Identical B20:26 / B26:32 interventions with separate receiver contexts."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4696_predict import *
import traceback
def start(run):
    tag,stage=sys.argv[1:3]
    assert tag in ('glm','qwen','llama')
    s.tag=tag;s.folder=Q if tag=='qwen'else G if tag=='glm' else llama
    check_write(B,3*2**30)
    s.out=B/stage;s.out.mkdir()
    s.cols=read(B/'llama.json')['colors'] if tag=='llama' else read(runner.R/(tag+'.json'))['colors']
    assert sha(B/'protocol.md')==read(B/'seal.json')[str((B/'protocol.md').relative_to(ROOT))]
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        t.manual_seed(4612);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4612,seal=sha(B/'seal.json'),code={f.name:sha(f)for f in Path(__file__).parent.glob('p4696_*.py')},docs={f.name:sha(f)for f in B.glob('*.md')},gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            assert len(s.net.model.layers)==(32 if tag=='llama' else 40)
            run()
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
@t.no_grad()
def run():
    trainonly=s.out.name=='lt'
    doc=read(B/('lt.json' if trainonly else f'{s.tag}.json'))
    rows=doc['rows']
    rec,don=gpu(doc['edges']).T
    focus=t.where((rec%8)<4)[0]
    r,d=rec[focus],don[focus]
    s.init_scores()
    x,p=runner.inputs([row['ids'] for row in rows])
    idx=ar(len(rows))
    slots=p[:,None]+ar(4)-3
    mask=ar(s.W)[None,None,None,:]<=slots[:,None,:,None]
    lo,hi=[gpu([row[key]for row in rows])for key in ['lo','hi']]
    assert (hi+hi-lo<=slots[:,0]).all() and (hi[rec]==hi[don]).all() and (p[rec]==p[don]).all()
    span=(ar(s.W)[None,:]>=lo[:,None])&(ar(s.W)[None,:]<hi[:,None])
    rot=tuple(v[0,slots]for v in s.rot)
    errors={}
    layers=len(s.net.model.layers)
    table=gpu(cells(len(rows)//8).reshape(-1,6,4)[:,[0,5]].reshape(-1,4))
    rr=r[table[:,[0,2]]].flatten().repeat_interleave(len(doses))
    assert t.equal(r[table[:,0]],r[table[:,1]])
    dose=t.tensor(doses,device='cuda').reshape(1,1,-1,1,1)
    live={}
    rescue={}
    test={}
    logs=[]
    s.log('start',1)
    for k in range(layers):
        h=x[idx[:,None],slots]
        if k in [0,4,8,14]:
            pooled=t.bmm(span[:,None].float(),x)/span.sum(1)[:,None,None]
            np.save(s.out/f'f{k}.npy',array(t.cat([pooled,x[idx,hi-1][:,None],h],1)))
        if k==14:
            replay=h.clone()
            if not trainonly:
                forecast(s.tag,s.out,doc)
                s.log('locked',26)
            live['ABC']=h[rec]
        if k==20 and not trainonly:
            live['C']=live['ABC'].clone()
            for mode in ['A','B','AB']:live[mode]=h[rec]
            for mode in ['saveA','wrongA']:rescue[mode]=live['ABC'][focus]
            for mode in ['A','B','AB']:test[mode]=h[rr]
        if k==26 and not trainonly:
            live['BC']=live['C'].clone()
            live['AC']=live['ABC'].clone()
            for mode in ['saveB','wrongB']:rescue[mode]=live['ABC'][focus]
        with s.layers(k)as (block,):
            mem=[]
            for st in range(0,len(x),32):
                part=x[st:st+32]
                cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                kv=tuple(t.cat(v)for v in zip(*mem))
                args=(block,kv,slots,mask,rot,rows)
                advance(*args,replay,idx)
                ref=x[idx[:,None],slots]
                check(errors,'replay',array((replay-ref)/(1+ref.abs())))
                window='A' if 20<=k<26 else 'B' if 26<=k<32 else 'C'
                for mode,v in live.items():
                    advance(*args,v,rec,don if window in mode else None)
                if not trainonly and k>=20:
                    if k<32:
                        w,other,near,size=instrument(block,kv,h,mask,rot,rows,r,d)
                        wrong=resize(w.roll(12,0),norm(w))
                        check(errors,'wrong',array((norm(wrong)-norm(w))/norm(w)))
                        # Mean of two receiver-specific midpoints and half-differences.
                        a,b,c,e=table.T
                        mid=(w[a]+w[b]+w[c]+w[e])*.25
                        diff=(w[a]-w[b]+w[c]-w[e])*.25
                        logs.append(array(t.stack([norm(mid),norm(diff)],1)))
                        inj=mid[:,None,None]+dose*diff[:,None,None]
                        inj=inj.expand(-1,2,-1,-1,-1).flatten(0,2)
                        check(errors,'shared',array(inj.reshape(len(a),2,len(doses),4,s.H).diff(dim=1)))
                    for mode,v in rescue.items():
                        if window==mode[-1]:
                            advance(*args,v,r,write_delta=w if mode.startswith('save')else wrong)
                        else:advance(*args,v,r,d)
                    for mode,v in test.items():
                        advance(*args,v,rr,write_delta=inj if window in mode else None)
                    if k<32:del inj,w,other,near,wrong
                del kv,args
        s.log('B'+str(k),int(np.interp(k+1,[0,14,layers],[1,25,98])))
    scores={key:array(last_score(v[:,-1]))for key,v in {**live,**rescue}.items()}
    scores['dynamic']=scores.pop('ABC')
    scores['base']=array(s.score(x,p))
    check(errors,'end',array(last_score(replay[:,-1]))-scores['base'])
    for key,v in test.items():scores['dose'+key]=array(last_score(v[:,-1])).reshape(len(table),2,len(doses),11)
    assert all(np.isfinite(v).all()for v in scores.values())
    np.savez(s.out/'arms.npz',**scores,focus=array(focus).astype(int),midnorm=np.array(logs))
    write(s.out/'audit.json',dict(n=len(rows),edges=len(rec),errors=errors,host=psutil.Process().memory_info().peak_wset,cols=s.cols))
if __name__=='__main__':
    old.verify(B/'seal.json')
    if sys.argv[1]=='llama':old.verify(B/'llama_seal.json')
    start(run)
