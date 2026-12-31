"""P4793. Native free-run with per-step access, based on P4792. Cache replay adapted from P4788."""
from p4793_panel import *
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
from research_models import run_serial
import traceback,platform,psutil,os
MAX=22

def blank(row,arm):
    return dict(**row,arm=arm,tokens=[],logit=[],lp=[],rival=[],text='',stop=None,applied=[])
def design(doc):
    if stage=='base':return [blank(r,'natural')for r in doc['rows']]
    return [blank(doc['rows'][i],k)for i in spec['receivers']for k in spec['arms']]
def effects(b,z,data,active,step,traces):
    w=b.mlp.down_proj.weight
    dx=t.zeros(len(z),w.shape[0],device='cuda')
    jobs=collections.defaultdict(list)
    for j,i in enumerate(active):
        r=data[i];q=str(r['seq']);h=spec['cases'][q]
        if step!=0 and step!=h['at']:continue
        site='D' if step else 'A';arm=spec['arms'][r['arm']][int(step!=0)]
        key=r['detail'] if step else r['action']
        rev=r['action'] if step else r['detail']
        jobs[key,rev,site].append((j,arm,r,h))
    for (key,rev,site),items in jobs.items():
        js=gpu([q[0]for q in items]);sub=z[js]
        group=spec['groups'][key]
        ids=group['units'];cols=w[:,ids].T
        def get(idx):return sub[:,idx]@w[:,idx].T
        own=get(ids);n=own.norm(dim=1,keepdim=True)
        off=sub.clone();off[:,ids]=0
        err=float((b.mlp.down_proj(off)-b.mlp.down_proj(sub)+own).abs().max());assert err<.01
        traces['zero']=max(traces['zero'],err)
        codes=np.array([q[1]for q in items])
        d=-own
        for code in set(codes):
            loc=np.where(codes==code)[0];ix=gpu(loc)
            if code=='n':d[ix]=0
            elif code=='x' or code=='c':
                a=get(group['ctrl']if code=='c'else spec['groups'][rev]['units'])[ix]
                d[ix]=-t.nn.functional.normalize(a,dim=-1)*n[ix]
            elif code in ('s','o','p'):
                source=gpu([items[j][3][code]for j in loc])
                donor=gpu(bank[site])[source][:,ids]@cols
                assert (donor.norm(dim=1)>0).all()
                d[ix]+=t.nn.functional.normalize(donor,dim=-1)*n[ix]
            else:assert code=='z'
        dx[js]=d
        vals=cpu(t.cat([n,d.norm(dim=1,keepdim=True),(d+own).norm(dim=1,keepdim=True)],1))
        for j,(_,arm,r,h)in enumerate(items):
            a,m,y=map(float,vals[j]);assert a>0
            if arm!='n':assert abs((y if arm in 'sop'else m)/a-1)<1e-4
            r['applied'].append(dict(step=step,key=key,op=arm,own=a,change=m,remaining=y,matchedHistory=r['tokens']==h['tokens'][:step]))
    return dx
@t.no_grad()
def work(doc):
    data=design(doc);D=doc['model']['blocks'];target=D-4
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    cache=cache_weights()
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    x,p=runner.inputs(doc['seq']);W=s.W
    base=gpu([r['seq']for r in data]);active=np.arange(len(data));origin=base.clone()
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    kv={};checks=[];traces={'zero':0.};ctx={}
    mask=gpu([[k in span for k in range(W)]for span in doc['spans']]).float()
    # History rows index distinct early prefixes; gather by parent, then fan out after target.
    for step in range(MAX):
        if step:
            keys=[(data[i]['seq'],*data[i]['tokens'][:step])for i in active]
            look={};reps=[];inv=[]
            for k,key in enumerate(keys):
                if key not in look:look[key]=len(look);reps.append(k)
                inv.append(look[key])
            reps=gpu(reps);inv=gpu(inv);parent=origin[reps]
            pos=p[base[gpu(active)]];earlypos=pos[reps]
            tokens=t.tensor([data[int(active[k])]['tokens'][-1]for k in cpu(reps)])
            x=s.load('model.embed_tokens.weight',tokens)[:,None]
            if step==1:
                refs=[k for k,d in enumerate(data) if d['arm']=='natural'][:8]
                rr=[doc['seq'][data[k]['seq']]+data[k]['tokens'] for k in refs]
                lens=gpu([len(v)-1 for v in rr])
                ref=s.load('model.embed_tokens.weight',t.tensor([v+[0]*(W+1-len(v))for v in rr]))
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:take(v)for k,v in cache[j].items()},assign=True)
            if step==1:ref=b(ref,position_embeddings=tuple(a[:,:W+1]for a in rot),use_cache=False)
            if j==target:zs=[];inputm=[]
            if step==1 and j in (0,8,14,target):
                traces['next'+str(j)]=cpu(x[:,0])
            if not step and j in (0,8,14,target):
                traces['h'+str(j)]=cpu(t.stack([((mask/mask.sum(1,keepdim=True))[:,None]@x).squeeze(1),x[ar(len(x)),p]]))
            if step:
                order=parent if j<=target else later
                pp=earlypos if j<=target else pos
                prev=kv.pop(j)
            mem=[]
            for start in range(0,len(x),96 if step else 32):
                sl=slice(start,start+(96 if step else 32));h=x[sl];i=ar(len(h))
                hooks=[]
                if j==target:
                    loc=0 if step else p[sl]
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:zs.append(args[0][i,loc])))
                    hooks.append(b.mlp.register_forward_pre_hook(lambda m,args:inputm.append(args[0][i,loc])))
                if not step:
                    past=Cache();att=None;emb=s.rot
                else:
                    ids=order[sl].cpu()
                    past=Past(tuple(v[ids].cuda()for v in prev))
                    pe=pp[sl];emb=tuple(z[0,pe+step,None,:]for z in rot)
                    att=t.cat([ar(W)[None]<=pe[:,None],t.ones(len(h),step,dtype=t.bool,device='cuda')],1)[:,None,None]
                try:h.copy_(b(h,position_embeddings=emb,past_key_values=past,attention_mask=att,use_cache=False))
                finally:
                    for hook in hooks:hook.remove()
                mem.append(tuple(u.cpu()for u in past.full))
                del past
            if step:del prev
            kv[j]=tuple(t.cat(z)for z in zip(*mem));del mem
            if j==target:
                z=t.cat(zs);u=t.cat(inputm)
                gate,up=b.mlp.gate_up_proj(u).chunk(2,dim=-1)
                gate=t.nn.functional.silu(gate)
                err=float((gate*up-z).abs().max());checks.append(err);assert err<.03,err
                indices=inv if step else base
                if stage=='base' and step<=6:
                    np.savez(s.out/f'raw{step}.npz',active=active,gate=cpu(gate[indices]),up=cpu(up[indices]),z=cpu(z[indices]))
                if stage!='base':
                    change=effects(b,z[indices],data,active,step,traces)
                if not step:
                    pos=p[base];x=x[base]
                    if stage!='base':x[ar(len(data)),pos]+=change
                else:
                    x=x[inv]
                    if stage!='base':x[:,0]+=change
                del zs,z,u,inputm,up,gate
            b.to_empty(device='meta')
            if not step and j%8==7:progress(10+int(14*(j+1)/D),'prefill B'+str(j))
        if step==1:
            err=float((ref[ar(len(refs)),lens]-x[gpu(refs),0]).abs().max())
            checks.append(err);assert err<.1,err
            del ref
        last=x[ar(len(x)),0 if step else pos]
        vals,ids,den=logits(last)
        if stage!='base' and step<=6:
            test=[(a,int(i))for a,i in enumerate(active) if step==0 or spec['cases'][str(data[i]['seq'])]['at']==step]
            if test:
                want=[spec['cases'][str(data[i]['seq'])]['tokens'][step]for a,i in test]
                toks=np.unique(want+ids[[a for a,i in test],0].tolist())
                scores=cpu(s.net.model.norm(last[gpu([a for a,i in test])])@s.load('lm_head.weight',toks.tolist()).T)
                for k,(a,i) in enumerate(test):
                    assert abs(scores[k,np.searchsorted(toks,ids[a,0])]-vals[a,0])<.01
                    logit=float(scores[k,np.searchsorted(toks,want[k])])
                    rival=int(ids[a,int(ids[a,0]==want[k])]);margin=logit-float(vals[a,int(ids[a,0]==want[k])])
                    data[i]['applied'][-1].update(target=want[k],score=logit,competitor=rival,margin=margin)
        nextids=[]
        for a,k in enumerate(active):
            r=data[k]
            if not r['stop']:
                v=int(ids[a,0]);eos=s.net.config.eos_token_id
                r['tokens'].append(v);r['logit'].append(float(vals[a,0]));r['lp'].append(float(vals[a,0]-den[a]));r['rival'].append([int(ids[a,1]),float(vals[a,1])])
                r['text']=tok.decode(r['tokens'],skip_special_tokens=True)
                if not step:r['lead']=r['text']
                if v in (eos if isinstance(eos,list)else [eos]):r['stop']='EOS'
                elif re.search(r'[.!?。？！]|\n',r['text'].lstrip()):r['stop']='boundary'
                elif step==MAX-1:r['stop']='limit'
            if step==0 or not r['stop']:nextids.append(a)
        active=active[nextids];later=gpu(np.array(nextids,dtype=np.int64));origin=(inv if step else base)[later]
        del x
        progress(24+int(74*(step+1)/MAX),f'token {step+1}/{MAX} remaining {len(active)}')
        if step in (0,1,5,10,15):write(s.out/'partial.json',data)
        if not len(active):break
    if stage=='base':
        box={}
        for r in data:r['at']=findstep(r,tok)
        for step in range(7):
            raw=np.load(s.out/f'raw{step}.npz')
            for k in ('gate','up','z'):
                field=('D'if step else 'A')+k
                if field not in box:box[field]=np.zeros((len(data),raw[k].shape[1]),np.float32)
                sel=[i for i,v in enumerate(raw['active'])if not step or data[v]['at']==step]
                box[field][raw['active'][sel]]=raw[k][sel]
            raw.close()
        np.savez(s.out/'nodes.npz',**box)
        with np.load(s.out/'nodes.npz')as f:
            for k,v in box.items():assert np.array_equal(f[k],v)
        for step in range(7):(s.out/f'raw{step}.npz').unlink()
    write(s.out/'outputs.json',data)
    (s.out/'partial.json').unlink(missing_ok=True)
    np.savez(s.out/'trace.npz',**traces)
    write(s.out/'audit.json',dict(checks=checks,steps=step+1,n=len(data)))
def go(tag):
    global bank,spec
    check_write(R,8<<30)
    assert tag=='glm'
    if stage!='base':
        verify(R/'lock.json')
        spec=read(R/'test.json');bank=dict(np.load(R/'bank.npz'))
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'panel.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4793);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4793,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size;s.init_scores()
            work(doc);s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':
    stage=sys.argv[1];assert stage in ('base','test');go('glm')
