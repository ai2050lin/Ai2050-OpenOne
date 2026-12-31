"""Causal interventions at two B36/B38 positions. Fixed old history goes only into the delayed replay."""
from p4794_panel import *
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=56
def design(doc):
    data=[]
    for i,h in enumerate(doc['rows']):
        for name,(early,now) in h['arms'].items():
            data.append(dict(seq=i,arm=name,early=early,now=now,tokens=[],logit=[],lp=[],rival=[],text='',stop=None,applied=[]))
    return data
def act(b,layer,z,g,u,x,pos,earlier,data,doc,trace):
    w=b.mlp.down_proj.weight;B=len(data);site=str(layer);rows=doc['rows']
    ref=read(R/'groups.json')[site]
    # cache native trajectories on the exact history for both the untouched and early-damaged path
    block=np.array([j for j,r in enumerate(data)if r['now']=='nn'])
    trace['rows']=block
    trace['native'+site]=cpu(t.stack([g[block,1],u[block,1],z[block,1]]))
    for where,field,positions in [(0,'early',earlier),(1,'now',pos)]:
        jobs=collections.defaultdict(list)
        for k,r in enumerate(data):
            op=r[field][int(layer==38)]
            row=rows[r['seq']]
            if where==0 and op=='n':continue
            key=row.get('oldkey')if where==0 else None
            key=key or row['detail']
            jobs[key].append((k,op,row,r))
        for key,items in jobs.items():
            js=gpu([a[0] for a in items]);xx=z[js,where]
            h=ref[key];ids=h['units']
            own=xx[:,ids]@w[:,ids].T;norm=own.norm(dim=1,keepdim=True)
            assert (norm>0).all()
            orig=xx[:4].clone();orig[:,ids]=0
            err=float((b.mlp.down_proj(orig)-b.mlp.down_proj(xx[:4])+own[:4]).abs().max())
            trace['zero']=max(trace['zero'],err);assert err<.01,err
            delta=-own
            ops=np.array([a[1]for a in items])
            for op in sorted(set(ops)):
                ii=np.flatnonzero(ops==op);q=gpu(ii)
                if op=='n':delta[q]=0;continue
                if op=='z':continue
                if op in ['c','x']:
                    alt=h['ctrl']if op=='c'else ref[h['wrong']]['units']
                    donor=xx[q][:,alt]@w[:,alt].T
                    delta[q]=-t.nn.functional.normalize(donor,dim=1)*norm[q]
                else:
                    source=[items[l][2]['sources'][op] for l in ii]
                    donor=gpu(bank[layer][source][:,ids])@w[:,ids].T
                    assert (donor.norm(dim=1)>0).all()
                    delta[q]+=t.nn.functional.normalize(donor,dim=1)*norm[q]
            vals=cpu(t.cat([norm,delta.norm(dim=1,keepdim=True),(delta+own).norm(dim=1,keepdim=True)],1))
            for a,(_,op,_,r)in enumerate(items):
                n,m,y=map(float,vals[a])
                if op!='n':assert abs((m if op in 'zcx'else y)/n-1)<1e-4
                r['applied'].append(dict(layer=layer,site=field,op=op,key=key,own=n,change=m,retained=y))
            x[js,positions[js]]+=delta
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
    prior=gpu([h['earlier'] for h in doc['rows']])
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
            if j in [36,38] and step==0:zs=[];inputm=[]
            if step==1 and j in (0,8,14,target):
                traces['next'+str(j)]=cpu(x[:,0])
            if step:
                order=parent if j<=target else later
                pp=earlypos if j<=target else pos
                prev=kv.pop(j)
            mem=[]
            for start in range(0,len(x),96 if step else 32):
                sl=slice(start,start+(96 if step else 32));h=x[sl];i=ar(len(h))
                hooks=[]
                if j in [36,38] and step==0:
                    loc=t.stack([prior[sl],p[sl]],1) if j==36 else t.stack([prior[base][sl],pos[sl]],1)
                    i=i[:,None]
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
            if not step and j in [36,38]:
                z=t.cat(zs);inp=t.cat(inputm)
                gate,up=b.mlp.gate_up_proj(inp).chunk(2,-1);gate=t.nn.functional.silu(gate)
                err=float((gate*up-z).abs().max());assert err<.03,err;checks.append(err)
                if j==36:
                    pos=p[base];x=x[base];z=z[base];gate=gate[base];up=up[base]
                act(b,j,z,gate,up,x,pos,prior[base],data,doc,traces)
                del z,gate,up,inp,zs,inputm
            if step and j==36:x=x[inv]
            b.to_empty(device='meta')
            if not step and j%8==7:progress(10+int(14*(j+1)/D),'prefill B'+str(j))
        if step==1:
            err=float((ref[ar(len(refs)),lens]-x[gpu(refs),0]).abs().max())
            checks.append(err);assert err<.1,err
            del ref
        last=x[ar(len(x)),0 if step else pos]
        vals,ids,den=logits(last)
        if step==0:
            want=[doc['rows'][d['seq']]['target'] for d in data]
            vocab=np.unique(want+ids[:,0].tolist())
            scores=cpu(s.net.model.norm(last)@s.load('lm_head.weight',vocab.tolist()).T)
            assert np.max(abs(scores[np.arange(len(data)),np.searchsorted(vocab,ids[:,0])]-vals[:,0]))<.01
            for j,r in enumerate(data):
                val=float(scores[j,np.searchsorted(vocab,want[j])]);k=int(ids[j,0]==want[j])
                r.update(score=val,target=want[j],competitor=int(ids[j,k]),margin=val-float(vals[j,k]))
        nextids=[]
        for a,k in enumerate(active):
            r=data[k]
            if not r['stop']:
                v=int(ids[a,0]);eos=s.net.config.eos_token_id
                r['tokens'].append(v);r['logit'].append(float(vals[a,0]));r['lp'].append(float(vals[a,0]-den[a]));r['rival'].append([int(ids[a,1]),float(vals[a,1])])
                r['text']=tok.decode(r['tokens'],skip_special_tokens=True)
                if not step:r['lead']=r['text']
                if v in (eos if isinstance(eos,list)else [eos]):r['stop']='EOS'
                elif re.search(r'[.!?。？！]',r['text'].lstrip()):r['stop']='boundary'
                elif step==MAX-1:r['stop']='limit'
            if step==0 or not r['stop']:nextids.append(a)
        active=active[nextids];later=gpu(np.array(nextids,dtype=np.int64));origin=(inv if step else base)[later]
        del x
        progress(24+int(74*(step+1)/MAX),f'token {step+1}/{MAX} remaining {len(active)}')
        if step in (0,1,5,10,15):write(s.out/'partial.json',data)
        if not len(active):break
    write(s.out/'outputs.json',data)
    (s.out/'partial.json').unlink(missing_ok=True)
    np.savez(s.out/'trace.npz',**traces)
    write(s.out/'audit.json',dict(checks=checks,steps=step+1,n=len(data)))
def go(tag):
    global bank
    verify(R/(stage+'lock.json'))
    bank={j:np.load(R/'base'/f'nodes{j}.npz')['z'] for j in (36,38)}

    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/(stage+'.json'));assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4794);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4794,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    from p4794_first import verified
    stage='long'
    if not (R/'longlock.json').exists():
        doc=read(R/'first.json');y=verified('first')
        # Post hoc stopping-rule check. Replay every branch, not only the changed answers.
        tokenizer=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
        ids=set()
        for x in y:
            if x['arm'] not in ['both','equal']:continue
            h=doc['rows'][x['seq']]
            a=assess(h|dict(text=tokenizer.decode(h['history']+x['tokens']),tokens=h['history']+x['tokens'],stop=x['stop']),tokenizer)
            if a['category']not in ['quantity','specific']:ids.add(x['seq'])
        print('posthoc',len(ids),flush=True)
        spec=dict(model=doc['model'],rows=[doc['rows'][i]|dict(firstRow=i)for i in sorted(ids)],seq=[doc['seq'][i]for i in sorted(ids)])
        write(R/'long.json',spec)
        write(R/'longlock.json',links([R/'firstlock.json',R/'first/done.json',R/'long.json',src/'p4794_long.py',R/'long.md']))
    go('glm')
