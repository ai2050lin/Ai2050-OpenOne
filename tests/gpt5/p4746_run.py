"""Local P4746, native B0-7 masks and per-block common-write clamp with forecast replay."""
from p4740_run import s,runner,cpu,gpu,ar,natural,last_score,platform,traceback,run_serial,step,save,features,full,F,seal
from p4746_predict import *
arms=['natural','delete','near','restore','predict','shuffle','alias','diff','same','random','opposite','low','scaled','equalCost']
def taps(block,x,mask=None):
    side=[]
    h=block.self_attn.o_proj.register_forward_hook(lambda m,a,o:side.append(o))
    try:out=block(x,position_embeddings=s.rot,attention_mask=mask,use_cache=False)
    finally:h.remove()
    return out,side[0]
def shallow(b,x,u,mask,acc,subdata,saveid,att,diag):
    for start in range(0,len(x),32):
        sl=slice(start,start+32);v=x[sl];z=u[sl];q=mask[sl]
        tri=t.ones(s.W,s.W,device='cuda',dtype=t.bool).tril()
        off=tri.tril(-1)[None]&q[:,:,None]&q[:,None,:]
        a,base=taps(b,v);c,no=taps(b,z,(tri[None]&~off)[:,None])
        if start==0:
            replay,_=taps(b,v,tri[None,None].expand(len(v),1,-1,-1))
            diag.append(float((a-replay).abs().max()))
        dif=base-no
        acc[sl]+=((q.float()/q.sum(1,True))[:,None]@dif).squeeze(1)
        idx=saveid[sl]
        if (idx>=0).any():att[idx[idx>=0]]+=dif[idx>=0]*q[idx>=0,:,None]
        v.copy_(a);z.copy_(c)
def corrections(delta,pred,ii):
    same=delta[ii^7];wrong=delta[ii^5];alias=delta[ii^1]
    length=delta.norm(dim=1,keepdim=True)
    fit=lambda x:F.normalize(x,dim=-1)*length
    p=pred[2]
    return t.stack([t.zeros_like(delta),delta,p,p[ii^4],fit(alias),fit(wrong),fit(same),fit(t.randn_like(p)),-p,pred[0],fit(p),fit(p[ii^4])])
@t.no_grad()
def run(doc):
    rows=doc['rows'];n=len(rows);end=doc['model']['blocks'];window,near=doc['windows']
    x,p=runner.inputs([r['ids']for r in rows]);ii=ar(n);u=x.clone()
    mask=gpu([[j in r['N']for j in range(s.W)]for r in rows])
    sub=ii[(ii//8%6==0)|(ii>=384*8)]
    saveid=t.full_like(ii,-1);saveid[sub]=ar(len(sub))
    acc=t.zeros_like(x[:,0]);att=t.zeros((len(sub),s.W,s.H),device='cuda')
    diag=[];fs={};shallowTrace=[];traces=[];deltas=[];obj=[];truth=[];eps=[]
    for j in range(end):
        if j in [0,8,14]:fs['h'+str(j)]=cpu(features(x,p,rows))
        if j==8:
            clean=x[sub];ab=t.where(mask[sub,:,None],u[sub],clean)
            # In addition to word-history block, restore only observed Attention or only observed MLP differences.
            mid=t.cat([ab,ab+att,clean-att],0)
            save('history',trace=np.stack(shallowTrace),sub=sub,mask=mask,diag=np.array(diag))
            del u,att,clean,ab,acc
            t.cuda.empty_cache()
        if j==14:
            out=train(s.tag,rows,fs)
            save('early',**fs,**out);seal('early')
            preds=[gpu(out['p'+str(k)])for k in [0,8,14]]
            fs.clear();del out
            start=x[ii,p]
            t.cuda.empty_cache();s.log('forecast sealed',28)
        if j==end-5:
            save('cut',native=x[ii,p]-start,interventions=state-start[None],early=mid[ar(len(mid)),p[sub].repeat(3)]-start[sub].repeat(3,1))
        with s.layers(j)as(b,):
            if j<8:
                shallow(b,x,u,mask,acc,None,saveid,att,diag)
                m=features(x,p,rows)[0];z=features(u,p,rows)[0]
                shallowTrace.append(cpu(t.stack([m,z,acc.clone()])))
            else:
                for q in mid.split(32):q.copy_(b(q,position_embeddings=s.rot,use_cache=False))
                if j<min(window+near):
                    for q in x.split(32):q.copy_(b(q,position_embeddings=s.rot,use_cache=False))
                else:
                    pre=x[ii,p];_,_,kv=natural(b,x,p,ii>=0,True);post=x[ii,p]
                    if j==min(window+near):state=pre[None].repeat(len(arms),1,1)
                    saveprev=state.clone()if j in window+near else None
                    step(b,kv,state,p)
                    eps.append(float((state[0]-post).abs().max()))
                    if j in window+near:
                        dw=post-pre;delta=within(dw);common=dw-delta
                        obj.append(j);truth.append(cpu(delta))
                        if j in near:state[2]=saveprev[2]+common
                        if j in window:
                            loc=window.index(j);pred=[v[loc]for v in preds]
                            r=corrections(delta,pred,ii)
                            active=[1]+list(range(3,len(arms)))
                            for index,extra in zip(active,r):state[index].copy_(saveprev[index]+common+extra)
                            del extra
                            del r
                        del saveprev
                    del kv
                    if j>=14:traces.append(cpu(post-start))
        s.log('B'+str(j),int(90*(j+1)/end))
    final=mid[ar(len(mid)),p[sub].repeat(3)].reshape(3,len(sub),s.H)
    validate=dict(mask_replay=max(diag),terminal_replay=max(eps),restore=float(abs(last_score(state[0])-last_score(state[3])).max()),
                  native=float(abs(last_score(x[ii,p])-last_score(state[0])).max()))
    write(s.out/'audit.json',validate)
    assert max(validate.values())<.01,validate
    save('live',blocks=np.array(obj),delta=np.stack(truth),stages=np.stack(traces),eps=np.array(eps),sub=sub)
    del x,mid,preds,traces,truth
    t.cuda.empty_cache()
    write(s.out/'arms.json',arms)
    full(state)
    (s.out/'scores.npz').rename(s.out/'main.npz')
    full(final)
    s.log('scored',98)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4746);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4746,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            run(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    if sys.argv[1]=='serial':run_serial(__file__)
    else:go(sys.argv[1])
