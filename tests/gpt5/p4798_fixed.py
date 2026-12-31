"""First-step interventions with native KV and free continuation."""
from p4798_freeze import *
from p4795_heads import *
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
arms='natural L C LC N NL NLC allQ qL qC qLC altV partV restV drop15 drop6 dropBoth dropCtrl L15 L6 C15 C6 LC15 LC6 matched15 matched6 ablate active swap replay deep36 deep38 injOff injFix injWrong injCtrl swapCtrl injGate injUp noC'.split()
def length(z):return z.norm(dim=-1).clamp_min(1e-10)
def prepare(doc):
    b=verified('base');refs=[(i+u,'base',-1)for i in doc['pairs']for u in [0,1]]
    doc['refs']=refs
    data=[dict(seq=i,case=c,arm=k,base=c,tokens=[],logit=[],lp=[],rival=[],text='',stop=None) for c,(i,_,_) in enumerate(refs) for k in arms]
    doc['cases']=[dict(expected=b[i]['tokens'])for i,_,_ in refs];doc['rows']=data
    span=[[u in doc['spans'][i]for u in range(s.W)]for i,_,_ in refs]
    part=[[u<len(doc['seq'][i])and doc['seq'][i][u]!=doc['seq'][i^1][u]for u in range(s.W)]for i,_,_ in refs]
    assert all(any(a)for a in part)
    return dict(span=gpu(span),part=gpu(part),heads=gpu([15,6]),base=gpu([x['base']for x in data]),flags={k:gpu([y['arm']==k for y in data])for k in arms})
def capture(Q,prefix,p,rot,A,folder):
    idx=A['heads'];A['Q']=Q[:,idx];K,V=(a[:,0]for a in prefix)
    q0=Q[:,idx,None];q,_=apply_rotary_pos_emb(q0,q0,*(a[0,p,None]for a in rot))
    sc=(q@K[:,None].transpose(-1,-2)).squeeze(2)/128**.5
    span=A['span'][:,None];valid=ar(s.W)[None,None]<=p[:,None,None]
    sc=sc.masked_fill(~valid,-t.inf)
    name=sc.masked_fill(~span,-t.inf);rest=sc.masked_fill(span,-t.inf)
    A.update(N=name.logsumexp(-1),L=rest.logsumexp(-1),U=name.softmax(-1)@V,C=rest.softmax(-1)@V,
             att=rest.softmax(-1),H=sc.softmax(-1)@V,K=K,V=V,p=p)
    np.savez(folder/'qkv.npz',**{k:cpu(A[k])for k in 'Q K V p N L U C att H span part'.split()},rotated=cpu(q[:,:,0]))
def attention(b,sl,A,out,tr):
    base=A['base'][sl];opp=base^1;heads=A['heads']
    x=out[:,0].view(-1,32,128)
    def f(k):return A['flags'][k][sl,None,None]
    def norm(a,ids):
        cols=(ids[:,None]*128+ar(128)[None]).flatten()
        return length(t.nn.functional.linear(a.flatten(1),b.self_attn.o_proj.weight[:,cols]))
    orig=x[:,heads];err=float((orig-A['H'][base]).abs().max())
    tr['attention']=max(tr['attention'],err);assert err<.01
    N,L,U,C=[A[k][base]for k in ('N','L','U','C')]
    NN,LL,CC=[A[k][opp]for k in ('N','L','C')]
    def mix(n,l,c,u=U):return c+t.sigmoid(n-l)[:,:,None]*(u-c)
    er=float((mix(N,L,C)-orig).abs().max());tr['mixErr']=max(er,tr['mixErr']);assert er<.01
    # Query of the other part over the recipient's unchanged cache.
    qa=A['Q'][opp,None].transpose(1,2)
    qa,_=apply_rotary_pos_emb(qa,qa,*(a[0,A['p'][base],None]for a in s.rot))
    sq=(qa@A['K'][base,None].transpose(-1,-2)).squeeze(2)/128**.5
    sq=sq.masked_fill(ar(s.W)[None,None]>A['p'][base,None,None],-t.inf)
    rq=sq.masked_fill(A['span'][base,None],-t.inf)
    lq=rq.logsumexp(-1);cq=rq.softmax(-1)@A['V'][base]
    dif=A['V'][opp]-A['V'][base]
    part=A['part'][base,:,None];att=A['att'][base]
    changes={'N':mix(NN,L,C),'NL':mix(NN,LL,C),'NLC':mix(NN,LL,CC,A['U'][opp]),
        'allQ':sq.softmax(-1)@A['V'][base],'qL':mix(N,lq,C),'qC':mix(N,L,cq),'qLC':mix(N,lq,cq),
        'altV':mix(N,L,C+att@dif),'partV':mix(N,L,C+att@(dif*part)),'restV':mix(N,L,C+att@(dif*(~part)))}
    delta=t.zeros_like(orig)
    for k,y in changes.items():delta=t.where(f(k),y-orig,delta)
    for k,y in [('L',mix(N,LL,C)),('C',mix(N,L,CC)),('LC',mix(N,LL,CC))]:
        for postfix,mask in [('',[1,1]),('15',[1,0]),('6',[0,1])]:
            delta=t.where(f(k+postfix),(y-orig)*gpu(mask)[None,:,None],delta)
    # Remove the non-name component without shifting the name attention share.
    delta=t.where(f('noC'),mix(N,L,t.zeros_like(C))-orig,delta)
    match=[]
    for a,v in [('15',[1,0]),('6',[0,1])]:
        r=orig*gpu(v)[None,:,None];delta=t.where(f('drop'+a),-r,delta);match.append(r)
    def scale(r,ids,target):
        r=r*(target/norm(r,ids))[:,None,None]
        e=float((norm(r,ids)/target-1).abs().max());tr['equal']=max(tr['equal'],e);assert e<1e-4
        return r
    target=t.minimum(*(norm(r,heads)for r in match))
    for r,key in zip(match,['matched15','matched6']):delta=t.where(f(key),-scale(r,heads,target),delta)
    for key in ('dropBoth','injOff','injFix','injWrong','injCtrl','injGate','injUp'):delta=t.where(f(key),-orig,delta)
    ctrl=gpu([7,4]);dc=t.where(f('dropCtrl'),-scale(x[:,ctrl],ctrl,norm(orig,heads)),0.)
    tr['out'].append(cpu(t.stack((norm(delta,heads),norm(dc,ctrl)),1)))
    x[:,heads]+=delta;x[:,ctrl]+=dc
def intervene(b,j,sl,A,z,raw,tr):
    team=A[str(j)];pick,other,bank=team
    c=A['base'][sl]
    def f(k):return A['flags'][k][sl,None]
    w=b.mlp.down_proj.weight
    def norm(a,ids):return length(t.nn.functional.linear(a,w[:,ids]))
    g,u=raw[:,0].chunk(2,-1);g=t.nn.functional.silu(g)
    x=z[:,0];a=x[:,pick];co=x[:,other]
    alt=bank[c^1];true=bank[c];n=norm(a,pick)
    er=float((g[:,pick]*u[:,pick]-a).abs().max());assert er<.01;tr['gateErr']=max(er,tr['gateErr'])
    matched=co*(n/norm(co,other))[:,None]
    e=float((norm(matched,other)/n-1).abs().max());tr['equal']=max(tr['equal'],e);assert e<1e-4
    actual=t.where(f('ablate')|f('injOff')|f('deep'+str(j)),0.,a)
    actual=t.where(f('swap')|f('injWrong'),alt,actual)
    actual=t.where(f('replay')|f('injFix'),true,actual)
    actual=t.where(f('injGate'),A['gate'+str(j)][c]*u[:,pick],actual)
    actual=t.where(f('injUp'),g[:,pick]*A['up'+str(j)][c],actual)
    x[:,other]=t.where(f('active'),co-matched,t.where(f('injCtrl'),A['ctrl'+str(j)][c],t.where(f('swapCtrl'),A['ctrl'+str(j)][c^1],co)))
    x[:,pick]=actual
    tr['nodes'+str(j)].append(cpu(t.stack([g[:,pick],u[:,pick],a,actual,co,x[:,other]],1)))
@t.no_grad()
def work(doc):
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    cache=cache_weights()
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    ids=[(i+u,'base',-1) for i in doc['pairs']for u in [0,1]];seq=[doc['seq'][i]for i,_,_ in ids]
    x,p=runner.inputs(seq);W=s.W
    A=prepare(doc);data=doc['rows'];N=len(data);base=A['base']
    active=np.arange(N);native=ar(len(x));pos=p[base]
    A['none']=gpu([False]*len(data))
    tr=dict(attention=0.,mixErr=0.,gateErr=0.,matchErr=0.,equal=0.,nodes36=[],nodes38=[],out=[])
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    s.rot=tuple(z[:,:W]for z in rot)
    for j in (36,38):
        bnk=np.load(R/f'base/raw{j}_0.npz')['z'][[i for i,_,_ in ids]]
        pick=doc['groups'][str(j)]['sel'];other=doc['groups'][str(j)]['ctrl']
        A[str(j)]=(gpu(pick),gpu(other),gpu(bnk[:,pick]));A['ctrl'+str(j)]=gpu(bnk[:,other])
        with np.load(R/f'base/raw{j}_0.npz')as src0:
            for role in ('gate','up'):A[role+str(j)]=gpu(src0[role][[i for i,_,_ in ids]][:,pick])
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
                if j==26:
                    hids=A['heads'];norm=b.input_layernorm
                    A['Q']=b.self_attn.q_proj(norm(x[native,p])).view(len(x),32,128)
                mem=[]
                for i in range(0,len(x),32):
                    past=Cache();u=x[i:i+32];hooks=[];sl=slice(i,i+len(u));buf=[]
                    try:u.copy_(b(u,position_embeddings=s.rot,past_key_values=past,use_cache=False))
                    finally:
                        for hook in hooks:hook.remove()
                    mem.append(past.full)
                prefix=tuple(t.cat(a)for a in zip(*mem));del mem,past
                if j==26:
                    capture(A['Q'],prefix,p,rot,A,s.out)
                if j<26:
                    kv[j]=(tuple(z.cpu()for z in prefix),tuple(z[native,:,p][:, :,None].cpu()for z in prefix))
                    if j==25:last=x[base,pos][:,None].clone()
                    if j in (6,13,19,25):progress(12+j//2,'prefix B'+str(j))
                    b.to_empty(device='meta');continue
            else:
                saved,tail=kv.pop(j)
                prefix=tuple(z.cuda()for z in saved)
                if step==1 and j<26:source=cpu(cur)
                else:source=previous
            more=[]
            for start in range(0,len(cur),160):
                sl=slice(start,start+160);c=cur[sl];h=last[sl]
                pp=curpos[sl];emb=tuple(z[0,pp+step,None] for z in rot)
                src=tuple(z[c]for z in prefix)
                if step:src=tuple(t.cat([a,d[source[sl]].cuda()],dim=2)for a,d in zip(src,tail))
                past=Past(src);hooks=[];grab=[]
                if not step and j==26:
                    hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:attention(b,sl,A,args[0],tr)))
                if not step and j in (36,38):
                    hooks.append(b.mlp.gate_up_proj.register_forward_hook(lambda m,args,res:grab.append(res)))
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:intervene(b,j,sl,A,args[0],grab.pop(),tr)))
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
            for k in tr:
                if isinstance(tr[k],list):tr[k]=np.concatenate(tr[k])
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
    verify(R/'lock.json');verify(R/'retry.json');verify(R/'rerun.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'test.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4798);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4798,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    stage='fixed';go('glm')
