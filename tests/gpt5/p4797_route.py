"""Fixed last-query causal interventions with unchanged prefix KV. Every suffix generated freely."""
from p4797_lock import *
from p4795_heads import *
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
def prepare(doc):
    r=doc['rows'];refs=doc['refs']
    spans=[doc['spans'][i]for i,_,_ in refs]
    selfIds={i:j for j,(i,a,_)in enumerate(refs)if a=='base'}
    for a in r:a.update(tokens=[],logit=[],lp=[],rival=[],text='',stop=None)
    fields={k:gpu([y[k]for y in r])for k in ('base','foreign','selfId','donor','opposite')}
    actions=[y['arm']for y in r]
    fields['flags']={k:gpu([a==k for a in actions])for k in set(actions)}
    fields['span']=gpu([[i in l for i in range(s.W)]for l in spans])
    fields.update(start=gpu([l[0]for l in spans]),end=gpu([l[-1]for l in spans]),size=gpu([len(l)for l in spans]))
    fields.update(heads=gpu(doc['heads']),ctrl=gpu(doc['ctrl']),refs=refs)
    assert all(x==list(range(x[0],x[-1]+1))for x in spans)
    return fields
def length(x):return x.norm(dim=-1).clamp_min(1e-12)
def patch(b,j,sl,A,z,gu,bank,tr):
    batch=A['refs'][sl];ii=ar(len(z));tail=A['end'][sl]
    inp=z[ii,tail]
    pick=A['col'];other=A['ctr']
    a=inp[:,pick];c=inp[:,other];w=b.mlp.down_proj.weight
    gate,up=gu.chunk(2,-1);gate=t.nn.functional.silu(gate)
    err=float((gate*up-a).abs().max());assert err<.03
    tr['gateErr']=max(tr['gateErr'],err)
    target=gpu(bank[[k if k>=0 else i for i,op,k in batch]])
    receiver=gpu(bank[[i for i,op,k in batch]])
    selfmask=gpu([op=='base'for _,op,k in batch])
    if selfmask.any():
        err=float(abs(receiver[selfmask]-a[selfmask]).max());assert err<.03,err
        tr['matchErr']=max(tr['matchErr'],err)
    def m(op):return gpu([a==op for i,a,k in batch])[:,None]
    def mag(x,ids):return length(t.nn.functional.linear(x,w[:,ids]))
    n=mag(a,pick);alt=target*(n/mag(target,pick))[:,None]
    suppress=c*(n/mag(c,other))[:,None]
    repl=m('alias')|m('wrong')
    actual=t.where(m('off'),0.,t.where(repl,alt,a))
    ctrl=t.where(m('ctrl'),c-suppress,c)
    z[ii[:,None],tail[:,None],pick]=actual
    z[ii[:,None],tail[:,None],other]=ctrl
    ratio=t.where(m('ctrl')[:,0],mag(c-ctrl,other),mag(alt,pick))/n
    er=float((ratio-1).abs().max());assert er<1e-4,er
    tr['equal']=max(tr['equal'],er)
    tr['nodes'+str(j)].append(cpu(t.stack((gate,up,a,actual),1)))
def interp(A,sl,idx,source):
    base=A['base'][sl];size=A['size'];start=A['start']
    loc=(ar(s.W)[None]-start[base,None])/(size[base,None]-1).clamp_min(1)
    pos=start[idx,None]+t.where(size[base,None]==1,.5,loc.clamp(0,1))*(size[idx,None]-1)
    lo=pos.floor().long();hi=pos.ceil().long()
    a=source[idx[:,None],lo]
    return a+(source[idx[:,None],hi]-a)*(pos-lo)[:,:,None]
def attention(b,j,sl,Q,past,prefix,valid,rot,A,out,tr):
    k,v=past.full;h=ar(32)//16
    q=Q.view(-1,1,32,128).transpose(1,2)
    q,_=apply_rotary_pos_emb(q,q,*rot)
    score=(q@k[:,h].transpose(-1,-2)).squeeze(2)*b.self_attn.scaling
    score=score.masked_fill(~valid[:,None],-t.inf)
    att=score.softmax(-1)
    whole=(att[:,:,None]@v[:,h]).squeeze(2)
    err=float((whole.flatten(1)-out[:,0]).abs().max());assert err<.01,err
    tr['attention']=max(tr['attention'],err)
    base=A['base'][sl];span=A['span'][base]
    mask=t.cat((span,t.zeros_like(span[:,:1])),1)[:,None]
    raw=((att*mask)[:,:,None]@v[:,h]).squeeze(2)
    def flag(k):return A['flags'].get(k,A['none'])[sl,None,None]
    kill=flag('erase')|flag('only')|flag('onlyCtrl')|flag('vAlias')|flag('vWrong')
    delta=t.where(kill,-raw,0.)
    if j==26:
        heads=A['heads'];ctr=A['ctrl'];opp=A['opposite'][sl];me=A['selfId'][sl]
        sh=ar(32)[None,:,None];sel=(sh==heads.view(1,1,-1)).any(-1,keepdim=True)
        ctrl=(sh==ctr.view(1,1,-1)).any(-1,keepdim=True)
        def norm(y):return length(t.nn.functional.linear(y.flatten(1),b.self_attn.o_proj.weight))
        def blend(x):return x*(norm(raw*sel)/norm(x))[:,None,None]
        alt=interp(A,sl,A['donor'][sl],prefix[1][:,0])
        av=(att[:,heads,:s.W]*span[:,None])@alt
        donor=t.zeros_like(raw);donor[:,heads]=av
        delta+=t.where(flag('only'),raw*sel,0.)
        delta+=t.where(flag('onlyCtrl'),blend(raw*ctrl),0.)
        delta+=t.where(flag('vAlias')|flag('vWrong'),blend(donor),0.)
        repaired=(att[:,heads,:s.W]*span[:,None])@prefix[1][me,0]
        arrow=delta[:,heads]
        arrow=t.where(flag('restoreV'),repaired-raw[:,heads],arrow)
        # Opposite-part Q rotated at the recipient position; leave every V fixed.
        qa=A['Q'][opp][:,heads,None]
        qa,_=apply_rotary_pos_emb(qa,qa,*rot)
        ka=interp(A,sl,A['foreign'][sl],A['K'])
        _,ka=apply_rotary_pos_emb(ka[:,None],ka[:,None],*s.rot)
        q0=q[:,heads];kv=k[:,0:1];vv=v[:,0]
        def logits(z,keys):return (z@keys.transpose(-1,-2)).squeeze(2)*b.self_attn.scaling
        s0=score[:,heads];sq=logits(qa,kv).masked_fill(~valid[:,None],-t.inf)
        def namescores(z):return t.cat([logits(z,ka),t.zeros_like(s0[:,:,:1])],-1)
        sK=namescores(q0);sQK=namescores(qa)
        rest=s0.masked_fill(mask,-t.inf);L=rest.logsumexp(-1)
        other=rest.softmax(-1)@vv
        L1=A['L'][opp]
        act0=s0.masked_fill(~mask,-t.inf)
        out0=whole[:,heads]
        logs=[]
        for key,values,Lv in [('base',s0,L),('q',sq,L),('k',sK,L),('l',s0,L1),('qk',sQK,L),('ql',sq,L1),('kl',sK,L1),('qkl',sQK,L1)]:
            nv=values.masked_fill(~mask,-t.inf);N=nv.logsumexp(-1)
            gate=t.sigmoid(N-Lv)
            cross=other+gate[:,:,None]*(nv.softmax(-1)@vv-other)
            logs.append(t.stack([N,Lv,gate],-1))
            if key=='base':
                e=float(abs(cross-out0).max());assert e<.01,e;tr['mixErr']=max(tr['mixErr'],e)
            else:arrow=t.where(flag(key),cross-out0,arrow)
        arrow=t.where(flag('realQ'),sq.softmax(-1)@vv-out0,arrow)
        altL=sq.masked_fill(mask,-t.inf).logsumexp(-1)
        otherQ=sq.masked_fill(mask,-t.inf).softmax(-1)@vv
        altgate=t.sigmoid(act0.logsumexp(-1)-altL)[:,:,None]
        arrow=t.where(flag('realOther'),altgate* (act0.softmax(-1)@vv)+(1-altgate)*otherQ-out0,arrow)
        arrow=t.where(flag('opposite'),A['H'][opp]-out0,arrow)
        delta[:,heads]=arrow
        tr['grid'].append(cpu(t.stack(logs,1)))
        tr['change'].append(cpu(t.stack([norm(raw*sel),norm(delta),length((prefix[1][base,0]-prefix[1][me,0])*span[:,:,None]).amax(-1)],1)))
    out[:,0]+=delta.flatten(1)
@t.no_grad()
def work(doc):
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    cache=cache_weights()
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    ids=doc['refs'];seq=[doc['seq'][i]for i,op,don in ids]
    x,p=runner.inputs(seq);W=s.W
    A=prepare(doc);data=doc['rows'];N=len(data);base=A['base']
    active=np.arange(N);native=ar(len(x));pos=p[base]
    A['none']=gpu([False]*len(data))
    tr=dict(attention=0.,mixErr=0.,gateErr=0.,matchErr=0.,equal=0.,grid=[],change=[])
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
                if j==26:
                    hids=A['heads'];norm=b.input_layernorm
                    A['Q']=b.self_attn.q_proj(norm(x[native,p])).view(len(x),32,128)
                    A['K']=t.cat([b.self_attn.k_proj(norm(y))[:,:,:128]for y in x.split(32)])
                if 14<=j<=25:
                    team=doc['teams'][str(j)];A['col']=gpu(team['units']);A['ctr']=gpu(team['ctrl'])
                    bank=np.load(R/f'base/mlp{j}.npz')['z'][:,team['units']]
                    tr['nodes'+str(j)]=[]
                mem=[]
                for i in range(0,len(x),32):
                    past=Cache();u=x[i:i+32];hooks=[];sl=slice(i,i+len(u));buf=[]
                    if 14<=j<=25:
                        def record(m,args,o):
                            n=o[ar(len(u)),A['end'][sl]];g,v=n.chunk(2,-1)
                            buf.append(t.cat([g[:,A['col']],v[:,A['col']]],1))
                        hooks.append(b.mlp.gate_up_proj.register_forward_hook(record))
                        hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:patch(b,j,sl,A,args[0],buf.pop(),bank,tr)))
                    try:u.copy_(b(u,position_embeddings=s.rot,past_key_values=past,use_cache=False))
                    finally:
                        for hook in hooks:hook.remove()
                    mem.append(past.full)
                prefix=tuple(t.cat(a)for a in zip(*mem));del mem,past
                if j==26:
                    U=A['Q'][:,hids,None];pr=tuple(z[0,p,None]for z in rot)
                    U,_=apply_rotary_pos_emb(U,U,*pr)
                    sc=(U@prefix[0][:,0:1].transpose(-1,-2)).squeeze(2)*b.self_attn.scaling
                    sc=sc.masked_fill(ar(W)[None,None]>p[:,None,None],-t.inf)
                    A['L']=sc.masked_fill(A['span'][:,None],-t.inf).logsumexp(-1)
                    A['H']=sc.softmax(-1)@prefix[1][:,0]
                    np.savez(s.out/'qkv.npz',q=cpu(A['Q'][:,hids]),k=cpu(A['K']),v=cpu(prefix[1][:,0]),h=cpu(A['H']),L=cpu(A['L']),mask=cpu(A['span']))
                if j<14:
                    kv[j]=(tuple(z.cpu()for z in prefix),tuple(z[native,:,p][:, :,None].cpu()for z in prefix))
                    if j==13:last=x[base,pos][:,None].clone()
                    if j in (6,13,19,25):progress(12+j//2,'prefix B'+str(j))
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
                    hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:attention(b,j,sl,grab.pop(),past,prefix,valid[sl],emb,A,args[0],tr)))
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
    verify(R/'lock.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'test.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4797);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4797,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    stage='route';go('glm')
