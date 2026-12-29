"""P4747. Two endogenous receivers, crossed predicted writes, matched-energy windows and calibrated aliases."""
from p4746_run import *
from p4747_panel import *
from p4746_run import shallow
import gc
NAT=['free','delete','own','X','Z','T','L','shuffle','goalMinus','goalPlus','goalRminus','goalRplus','nearMinus','nearPlus','nearRminus','nearRplus']
BLOCK=['freeZ','meanZ','ownZ','XZ','ZZ','TZ','LZ','shuffleZ']
IDENT=['natural','stress','restore','true','same','other','random','reverse','zero','trueOnly','sameOnly']
def log(txt,i):
    t.cuda.empty_cache();s.log(txt,i)
def advance(b,x):
    for h in x.split(32):h.copy_(b(h,position_embeddings=s.rot,use_cache=False))
def record(y,label):
    full(y)
    (s.out/'scores.npz').rename(s.out/(label+'.npz'))
def measure(a,b):return float((a-b).abs().max())
def main(tag,doc):
    rows=doc['rows'][:N];window,near=doc['windows'];start=min(window+near)
    s.cols=doc['cols'];s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    ii=ar(N);u=x.clone()
    mask=gpu([[j in r['N']for j in range(s.W)]for r in rows])
    saveid=t.full_like(ii,-1);acc=t.zeros_like(x[:,0]);diag=[]
    early=np.load(prev/tag/'history.npz')['trace'][-1,:,:N].copy()
    live=np.load(prev/tag/'live.npz');lens={}
    for j,v in zip(live['blocks'],live['delta']):lens[int(j)]=np.linalg.norm(v[:N],axis=1)
    paired={j:gpu(np.minimum(lens[w],lens[k]))[:,None]for w,k in zip(window,near)for j in (w,k)}
    pred=np.load(s.out/'pred.npy',mmap_mode='r')
    audit={};errors=[];cost=[];actual=[];comp=[];replay=[];new=[]
    for j in range(doc['model']['blocks']):
        if j==8:
            u=t.where(mask[:,:,None],u,x)
            live8=t.stack([features(x,p,rows)[0],features(u,p,rows)[0],acc])
            audit['h8']=measure(live8,gpu(early));audit['mask']=max(diag)
            assert max(audit.values())<.01,audit
            del early,live8,acc
            t.cuda.empty_cache()
        with s.layers(j)as(b,):
            if j<8:shallow(b,x,u,mask,acc,None,saveid,None,diag)
            elif j<start:
                advance(b,x);advance(b,u)
            else:
                if j==start:
                    st=x[ii,p][None].repeat(len(NAT),1,1)
                    zt=u[ii,p][None].repeat(len(BLOCK),1,1)
                for mode,(batch,state) in enumerate([(x,st),(u,zt)]):
                    pre=batch[ii,p];_,_,kv=natural(b,batch,p,ii>=0,True);post=batch[ii,p]
                    base=state.clone()if j in window or (not mode and j in near) else None
                    step(b,kv,state,p);replay.append(measure(state[0],post));del kv
                    if j in window+near:
                        if not mode:
                            w=post-pre;delta=within(w);mu=w-delta
                            length=paired[j];q=F.normalize(delta,dim=-1)*length
                            rand=F.normalize(t.randn_like(q),dim=-1)*length
                            ref=8 if j in window else 12
                            for a,v in enumerate([-q,q,-rand,rand]):
                                state[ref+a].copy_(base[ref+a]+w+v)
                            realized=t.stack([((state[ref+h]-base[ref+h])-w).norm(dim=-1)for h in range(4)])
                            errors.append(float(((realized-length.T).abs()/length.T.clamp_min(1e-6)).max()))
                            cost.append(cpu(t.cat([length.T,realized,delta.norm(dim=1)[None]])))
                            actual.append(j)
                            del realized,q,rand,v
                        if j in window:
                            if mode==0:
                                pp=gpu(pred[:,window.index(j)].copy())
                                comp.append(cpu(delta))
                                new.append(cpu((post-pre)))
                            else:
                                comp.append(cpu(within(post-pre)))
                                new.append(cpu(post-pre))
                            # The SAME natural group mean is imposed on both receivers.
                            for a,z in enumerate([0,delta,*pp,pp[0,ii^4]],1):
                                state[a].copy_(base[a]+mu+z)
                            del z
                            if mode:del pp
                    del base
        log('chain B'+str(j),int(60*(j+1)/doc['model']['blocks']))
    audit.update(replay=max(replay),energy=max(errors),reassemble=measure(last_score(st[2]),last_score(st[0])),
                 native=measure(last_score(x[ii,p]),last_score(st[0])),blocked=measure(last_score(u[ii,p]),last_score(zt[0])))
    del x,u,batch
    save('energy',actual=np.array(actual),lengths=np.stack(cost),replay=np.array(replay),changes=np.stack(new),delta=np.stack(comp))
    del new,comp
    write(s.out/'audit.json',audit)
    assert max(audit.values())<.01 and audit['energy']<.001,audit
    t.cuda.empty_cache()
    state=t.cat([st,zt]);del st,zt
    record(state,'chain')
    c=np.load(s.out/'chain.npz')['logits'];past=np.load(prev/tag/'main.npz')['logits']
    audit['prior']=float(np.max(abs(c[:2]-past[:2,:N])))
    write(s.out/'audit.json',audit);assert audit['prior']<.01,audit
    log('chain scored',62)

def match(doc,cal):
    items=read(R/'panel.json');n=len(items);rows=doc['rows'];m=2*n
    lab=np.array([r['gold']for r in rows[:2*m]])
    hit=np.r_[cal[:m,:11].argmax(-1),cal[m:,11:].argmax(-1)+11]==lab
    ok=hit.reshape(2,n,2).all((0,2))
    length=np.array([len(r['N']) for r in rows[:m]]).reshape(n,2)
    pairs=[]
    for i,u in enumerate(items):
        def pick(same,avoid):
            choices=[j for j,v in enumerate(items) if j!=i and j not in avoid and u['color']==v['color']and (u['season']==v['season'])==same]
            if not choices:return -1
            return min(choices,key=lambda j:(not ok[j],items[j]['family']!=u['family'],int(abs(length[i]-length[j]).sum()),j))
        w=pick(True,[]);a=pick(False,[]);f=pick(False,[a])
        pairs.append([w,a,f])
    return np.array(pairs),ok
def identity(tag,doc):
    rows=doc['rows'];window=doc['windows'][0];m=len(rows)//4;ii=ar(m)
    s.cols=doc['cols'];s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    cache=[];deltas=[];last=p[-m:];end=doc['model']['blocks']
    take=ar(len(rows))>=3*m
    for j in range(end):
        with s.layers(j)as(b,):
            if j<min(window):advance(b,x)
            else:
                pre=x[ii+3*m,last]
                if j==min(window):initial=pre.clone()
                _,_,kv=natural(b,x,p,take,True)
                cache.append(tuple(v.cpu() for v in kv))
                del kv
                if j in window:deltas.append(x[ii+3*m,last]-pre)
        log('identity B'+str(j),62+int(25*(j+1)/end))
    final=x[ar(len(rows)),p];del x
    cal=cpu(last_score(final[:2*m]));pairs,ok=match(doc,cal)
    save('match',pairs=pairs,ok=ok,cal=cal)
    seal('match')
    record(final[None],'natural')
    jx=gpu(pairs.clip(min=0)).repeat_interleave(2,0)*2+(ii%2)[:,None]
    w,r,h=jx.T
    state=initial[None].repeat(len(IDENT),1,1)
    costs=[]
    for j in range(min(window),end):
        with s.layers(j)as(b,):
            kv=tuple(a.cuda()for a in cache[j-min(window)])
            if j in window:base=state.clone()
            step(b,kv,state,last);del kv
            if j in window:
                v=deltas[window.index(j)];bad=v[r];true=v-bad;length=true.norm(dim=1,keepdim=True)
                fit=lambda z:F.normalize(z,dim=1)*length
                direction=fit(v[ii^1]-v[r^1]);wrong=fit(v[w^1]-v[r^1]);other=fit(v[h^1]-v[r^1])
                rand=fit(t.randn_like(true))
                for a,q in enumerate([bad,v,bad+direction,bad+wrong,bad+other,bad+rand,bad-direction,
                            bad+.5*true,bad+.5*true+.5*direction,bad+.5*true+.5*wrong],1):
                    state[a].copy_(base[a]+q)
                costs.append(cpu(t.stack([z.norm(dim=1)for z in [true,direction,wrong,other,rand]])))
                del base
        log('identity intervention B'+str(j),87+int(10*(j+1-min(window))/(end-min(window))))
    save('identity_writes',w=t.stack(deltas),lengths=np.stack(costs))
    record(state,'identity')
    audit=read(s.out/'audit.json')
    audit['identityReplay']=measure(last_score(state[0]),last_score(final[-m:]))
    audit['identityRestore']=measure(last_score(state[2]),last_score(final[-m:]))
    write(s.out/'audit.json',audit);assert max(audit.values())<.01,audit
@t.no_grad()
def run(doc):
    write(s.out/'arms.json',dict(chain=NAT+BLOCK,identity=IDENT))
    main(s.tag,read(prev/(s.tag+'.json')))
    gc.collect();t.cuda.empty_cache()
    identity(s.tag,doc)
def go(tag):
    check_write(R,10<<30)
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert sha(R/tag/'pred.npy')==read(R/tag/'prediction.json')['sha']
    s.tag=tag;s.folder=MODELS[tag];s.out=R/tag
    doc=read(R/f'{tag}.json');assert describe(tag)==doc['model']
    s.cols=doc['cols'];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4747);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4747,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
