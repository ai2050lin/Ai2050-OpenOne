"""Fixed last-query causal interventions with unchanged prefix KV. Every suffix generated freely."""
from p4795_panel import *
from p4795_heads import *
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
def prepare(doc):
    cases=doc['cases'];data=doc['rows']
    ids=doc['refs'];ix={v:i for i,v in enumerate(ids)}
    base=gpu([ix[r['seq']] for r in data])
    src=[];ops=[];units=[];ctrl=[]
    for r in data:
        a=r['arm'];c=cases[r['case']];h=c['src']
        k={'foreignMatch':'different','onlySwap':'different','ctrlSwap':'different','wideBack':'rephrase','foreign':'different','foreignCut':'different','foreignZ':'different','zOther':'different',
           'same':'same','zSame':'same','across':'across','headBack':'rephrase','zBack':'rephrase','slot':'slot','slotCut':'slot'}.get(a)
        u=h[k]if k else r['seq']
        src.append(u);ops.append(a)
        units.append(groups[c['label']]['units']);ctrl.append(groups[c['label']]['ctrl'])
        r.update(donor=u,tokens=[],logit=[],lp=[],rival=[],text='',stop=None)
    spans=[doc['spans'][i]for i in ids];start=gpu([s[0]for s in spans]);size=gpu([len(s)for s in spans])
    assert all(list(range(x[0],x[-1]+1))==x for x in spans)
    assert all(x[-1]<len(doc['seq'][i])-1 for x,i in zip(spans,ids))
    y=gpu([ix[v] for v in src]);off=ar(s.W)[None]-start[base,None]
    loc=t.where(size[base,None]==1,.5,off.float()/(size[base,None]-1).clamp_min(1))
    pos=start[y,None]+loc.clip(0,1)*(size[y,None]-1)
    flags={k:gpu([a in names for a in ops]) for k,names in dict(
        exchange='foreignMatch wideBack foreign foreignCut foreignZ same across slot slotCut'.split(),kill=['erase','eraseZ','only','onlyCtrl'],
        cut=['cut','cutZ','foreignCut','slotCut'],back=['headBack'],match=['match','foreignMatch'],only=['only'],onlyCtrl=['onlyCtrl'],onlySwap=['onlySwap'],ctrlSwap=['ctrlSwap'],
        off=['zOff'],clamp=['cutZ','eraseZ','foreignZ'],ctrl=['zCtrl'],donate=['zOther','zSame','zBack']).items()}
    fixed=gpu([r['seq']for r in data]);bank=np.load(R/'base/nodes36.npz')['z']
    col=gpu(units)
    z0=gpu(bank[cpu(fixed)[:,None],cpu(col)])
    z1=gpu(bank[np.asarray(src)[:,None],cpu(col)])
    hs=gpu([i in doc['route']['heads'] for i in range(32)])
    cs=gpu([i in doc['route']['controls'] for i in range(32)])
    return dict(base=base,src=y,lo=pos.floor().long(),hi=pos.ceil().long(),frac=(pos-pos.floor())[:,:,None,None],
        mask=(off>=0)&(off<size[base,None]),flags=flags,z0=z0,z1=z1,col=col,ctrl=gpu(ctrl),hs=hs,cs=cs)
def length(x):return x.norm(dim=1).clamp_min(1e-14)
def attention(b,j,route,sl,Q,past,prefix,valid,rot,A,out,tr):
    k,v=past.full;h=ar(32)//16
    q=Q.view(-1,1,32,128).transpose(1,2)
    q,_=apply_rotary_pos_emb(q,q,*rot)
    score=(q@k[:,h].transpose(-1,-2)).squeeze(2)*b.self_attn.scaling
    att=score.masked_fill(~valid[:,None],-t.inf).softmax(-1)
    ans=(att[:,:,None]@v[:,h]).reshape(len(Q),-1)
    err=float((ans-out[:,0]).abs().max());assert err<.01,err
    tr['attention']=max(tr['attention'],err)
    m=att[:,:,:s.W]*A['mask'][sl,None]
    raw=(m[:,:,None]@v[:,h,:s.W]).squeeze(2)
    ref=prefix[1].transpose(1,2)
    a=ref[A['src'][sl,None],A['lo'][sl]]
    donor=a+(ref[A['src'][sl,None],A['hi'][sl]]-a)*A['frac'][sl]
    alt=(m[:,:,None]@donor.transpose(1,2)[:,h]).squeeze(2)
    def flag(n):return A['flags'][n][sl,None,None]
    w=t.where(flag('exchange'),alt,raw)
    w=t.where(flag('kill'),0.,w)
    if j==route['layer']:
        sh=A['hs'][None,:,None];ch=A['cs'][None,:,None]
        def norm(r):return length(t.nn.functional.linear(r.flatten(1),b.self_attn.o_proj.weight))
        orig=norm(raw*sh);other=norm(raw*ch);borrow=norm(alt*sh)
        w=t.where(flag('cut')&sh,0.,w)
        w=t.where(flag('back')&sh,alt*(orig/borrow)[:,None,None],w)
        signal=t.where(flag('exchange'),alt,raw)
        n=norm(signal*sh)
        w=w-flag('match')*signal*ch*(n/norm(signal*ch))[:,None,None]
        w=t.where(flag('only'),raw*sh,w)
        w=t.where(flag('onlyCtrl'),raw*ch*(orig/other)[:,None,None],w)
        w=t.where(flag('onlySwap')&sh,alt,w)
        delta=alt-raw
        w=t.where(flag('ctrlSwap'),raw+delta*ch*(norm(delta*sh)/norm(delta*ch))[:,None,None],w)
        sel=(flag('match')|flag('onlyCtrl')|flag('ctrlSwap')).flatten()
        if sel.any():
            actual=norm(t.where(flag('onlyCtrl'),w,signal-w))
            expected=t.where(flag('ctrlSwap').flatten(),norm(delta*sh),n)
            er=float((actual[sel]/expected[sel]-1).abs().max());assert er<1e-4,er
            tr['equal']=max(tr['equal'],er)
        tr['head'].append(cpu(t.stack([orig,other,borrow,norm(w-raw),m[:,A['hs']].sum(2).mean(1)],1)))
        tr['mass'].append(cpu(m.sum(-1)))
    out[:,0]+=(w-raw).flatten(1)
def adjust(b,sl,A,gateup,Z,tr):
    g,u=gateup.chunk(2,-1);g=t.nn.functional.silu(g)
    err=float((g*u-Z).abs().max());assert err<.03
    tr['product']=max(tr['product'],err)
    i=ar(len(Z))[:,None];c=A['col'][sl];cc=A['ctrl'][sl];z=Z[i,c]
    tr['cells'].append(cpu(t.stack([g[i,c],u[i,c],z],1)))
    def project(ids,v):
        return t.nn.functional.linear(t.zeros_like(Z).scatter_(1,ids,v),b.mlp.down_proj.weight)
    own=project(c,z);n=length(own)
    orig=Z.clone();orig[i,c]=0.
    err=float((t.nn.functional.linear(orig,b.mlp.down_proj.weight)-t.nn.functional.linear(Z,b.mlp.down_proj.weight)+own).abs().max());assert err<.01
    tr['zero']=max(tr['zero'],err)
    def f(k):return A['flags'][k][sl,None]
    other=Z[i,cc]
    z1=A['z1'][sl]
    a=t.where(f('off'),0.,z)
    a=t.where(f('clamp'),A['z0'][sl],a)
    a=t.where(f('donate'),z1*(n/length(project(c,z1)))[:,None],a)
    red=t.where(f('ctrl'),other*(n/length(project(cc,other)))[:,None],0.)
    Z[i,c]=a;Z[i,cc]-=red
    real=length(t.where(f('ctrl'),project(cc,red),project(c,a)))
    sel=(f('donate')|f('ctrl')).flatten()
    if sel.any():
        er=float((real[sel]/n[sel]-1).abs().max());assert er<1e-4,er
        tr['equal']=max(tr['equal'],er)
    tr['dose'].append(cpu(t.stack([n,length(project(c,a-z)-project(cc,red))],1)))
@t.no_grad()
def work(doc):
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    cache=cache_weights()
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    ids=doc['refs'];seq=[doc['seq'][i]for i in ids]
    x,p=runner.inputs(seq);W=s.W
    A=prepare(doc);data=doc['rows'];N=len(data);base=A['base']
    active=np.arange(N);native=ar(len(x));pos=p[base];route=doc['route']
    tr=dict(zero=0.,attention=0.,product=0.,equal=0.,head=[],mass=[],cells=[],dose=[])
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    kv={};checks=[];poscheck=[]
    for step in range(MAX):
        if step:
            tokens=t.tensor([data[i]['tokens'][-1]for i in active])
            last=s.load('model.embed_tokens.weight',tokens)[:,None]
        else:last=x[base,pos][:,None].clone()
        cur=base[gpu(active)];curpos=pos[gpu(active)]
        good=(ar(W)[None]<curpos[:,None])
        valid=t.cat((good,t.ones((len(cur),step+1),device='cuda',dtype=t.bool)),1)
        for j,b in enumerate(s.net.model.layers):
            b.load_state_dict({k:take(v)for k,v in cache[j].items()},assign=True)
            if not step:
                mem=[]
                for i in range(0,len(x),32):
                    past=Cache();u=x[i:i+32]
                    u.copy_(b(u,position_embeddings=s.rot,past_key_values=past,use_cache=False))
                    mem.append(past.full)
                prefix=tuple(t.cat(a)for a in zip(*mem));del mem,past
                if j<14:
                    kv[j]=(tuple(z.cpu()for z in prefix),tuple(z[native,:,p][:, :,None].cpu()for z in prefix))
                    if j==13:last=x[base,pos][:,None].clone()
                    if j in (6,13):progress(12+j//2,'prefix B'+str(j))
                    b.to_empty(device='meta');continue
            else:
                saved,tail=kv.pop(j)
                prefix=tuple(z.cuda()for z in saved)
                if step==1 and j<14:source=cpu(cur)
                else:source=previous
            more=[]
            for start in range(0,len(cur),160):
                sl=slice(start,start+160);c=cur[sl];h=last[sl]
                pp=curpos[sl];emb=tuple(z[0,pp+step,None] for z in rot)
                src=tuple(z[c]for z in prefix)
                if step:src=tuple(t.cat([a,d[source[sl]].cuda()],dim=2)for a,d in zip(src,tail))
                past=Past(src);hooks=[];grab=[]
                if not step and 14<=j<36:
                    hooks.append(b.self_attn.q_proj.register_forward_hook(lambda m,args,o:grab.append(o[:,0])))
                    hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:attention(b,j,route,sl,grab.pop(),past,prefix,valid[sl],emb,A,args[0],tr)))
                if not step and j==36:
                    hooks.append(b.mlp.gate_up_proj.register_forward_hook(lambda m,args,o:grab.append(o[:,0])))
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:adjust(b,sl,A,grab.pop(),args[0][:,0],tr)))
                try:h.copy_(b(h,position_embeddings=emb,past_key_values=past,attention_mask=valid[sl,None,None],use_cache=False))
                finally:
                    for hook in hooks:hook.remove()
                more.append(tuple(z[:,:,W:].cpu()for z in past.full));del past,h,src
            kv[j]=(saved if step else tuple(z.cpu()for z in prefix),tuple(t.cat(a)for a in zip(*more)))
            del prefix,more
            if step:del saved,tail
            if not step and j in (17,23,29,35,39):progress(18+int((j-13)*.8),'branch B'+str(j))
            b.to_empty(device='meta')
        if not step:
            ni=gpu([i for i,r in enumerate(data)if r['arm']=='natural'])
            er=float((last[ni,0]-x[base[ni],pos[ni]]).abs().max())
            print('native error',er,'checks',{k:v for k,v in tr.items()if type(v)==float},flush=True)
            checks.append(er);assert er<.1
            for k in ('head','mass','cells','dose'):tr[k]=np.concatenate(tr[k])
            np.savez(s.out/'trace.npz',**tr);del x
        last=last[:,0]
        vals,ids,den=logits(last)
        if step==0:
            want=[doc['cases'][d['case']]['expected'][0] for d in data]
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
                elif re.search(r'[.!?。？！]|\n',r['text'].lstrip()):r['stop']='boundary'
                elif step==MAX-1:r['stop']='limit'
            if step==0 or not r['stop']:nextids.append(a)
        active=active[nextids];previous=np.array(nextids,dtype=np.int64)
        del last
        progress(39+int(59*(step+1)/MAX),f'token {step+1}/{MAX} remaining {len(active)}')
        if step in (0,3,10):write(s.out/'partial.json',data)
        if not len(active):break
    write(s.out/'outputs.json',data)
    (s.out/'partial.json').unlink(missing_ok=True)
    write(s.out/'audit.json',dict(checks=checks,steps=step+1,n=len(data)))
def go(tag):
    verify(R/'lock.json');verify(R/'retry.json');verify(R/'route.json');verify(R/'extraLock.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'extra.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4795);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4795,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    stage='extra';assert not(R/'extraLock.json').exists()
    verified('route');doc=read(R/'test.json');doc['rows']=[]
    for i,c in enumerate(doc['cases']):
        arms=['natural','only','onlyCtrl']
        if not c['scope'].startswith('kind_'):arms+=['cutZ']
        if 'foreign'in c['arms']:arms+=['foreignMatch','onlySwap','ctrlSwap']
        if 'headBack'in c['arms']:arms+=['wideBack']
        c['arms']=arms
        doc['rows'].extend(dict(case=i,seq=c['seq'],arm=k)for k in arms)
    write(R/'extra.json',doc)
    print(len(doc['rows']),flush=True)
    write(R/'extraLock.json',links([R/'route.json',R/'route/done.json',R/'extra.json',R/'extra.md',src/'p4795_extra.py']))
    go('glm')
