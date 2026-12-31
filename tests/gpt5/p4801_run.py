"""B26/H6 B29/H22 -> B36/9884 -> free answer. P4799 replay engine."""
from p4801_lock import *
from p4795_heads import *
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
def length(x):return x.norm(dim=-1).clamp_min(1e-12)
def arms():
    out=dict(natural='00',off='--',replay='RR',offCtrl='cc',AA='AA',BB='BB',SS='SS',AB='AB',BA='BA',offRestore='--')
    for key in 'AB':
        out.update({'h6'+key:key+'0','h22'+key:'0'+key,'ctrl'+key:key.lower()*2,'raw'+key:key*2,'fix'+key:key*2,'free'+key:key*2})
    for key in 'dropP dropI dropC dropPI dropAll ctrlP ctrlI ctrlC replayAll restoreP restoreI restoreC zero'.split():out[key]='00'
    return out
def make(doc):
    b=outputs('base');sel=doc['receivers'];ids=[v['seq']for v in sel]
    ref=list(dict.fromkeys(ids+[v[k]for v in sel for k in 'ABS']));index={v:i for i,v in enumerate(ref)}
    doc['cases']=[dict(expected=b[i]['tokens'],duo=[b[r[z]]['tokens'][0]for z in 'AB'])for i,r in zip(ids,sel)]
    doc['rows']=[dict(seq=i,case=c,base=c,arm=k,path=path,tokens=[],logit=[],lp=[],rival=[],text='',stop=None)for c,i in enumerate(ids)for k,path in arms().items()]
    return ids,ref,index
def prepare(doc,ids,ref,index):
    rows=doc['rows'];sp=[doc['spans'][i]for i in ref]
    assert all(l==list(range(l[0],l[-1]+1))for l in sp)
    with np.load(R/'base/native.npz') as f:
        A=dict(z=gpu(f['z'][ids]),teams=gpu([r['teams']for r in doc['receivers']]))
    A.update(base=gpu([r['base']for r in rows]),span=gpu([[i in l for i in range(s.W)]for l in sp]),size=gpu([len(l)for l in sp]),start=gpu([l[0]for l in sp]),
        flags={key:gpu([r['arm']==key for r in rows])for key in arms()},
        gamma=s.load('model.layers.36.post_attention_layernorm.weight'),proj=s.load('model.layers.36.mlp.gate_up_proj.weight',[9884,9884+13696]))
    for k in 'ABS':A[k]=gpu([index[r[k]] for r in doc['receivers']])
    for j in [0,1]:
        for k in '-RABScab':A[j,k]=gpu([v['path'][j]==k for v in rows])
    return A
def attention(b,j,sl,Q,past,prefix,valid,rot,A,out,tr):
    q=Q.view(-1,1,32,128).transpose(1,2)
    q,_=apply_rotary_pos_emb(q,q,*rot)
    k,v=past.full;h=ar(32)//16
    score=(q@k[:,h].transpose(-1,-2)).squeeze(2)/128**.5
    att=score.masked_fill(~valid[:,None],-t.inf).softmax(-1)
    whole=(att[:,:,None]@v[:,h]).squeeze(2)
    err=float((whole.flatten(1)-out[:,0]).abs().max());assert err<.01,err
    tr['attention']=max(tr['attention'],err)
    c=A['base'][sl];span=A['span'][c]
    p,head,ctrl=(0,6,4)if j==26 else (1,22,21)
    def f(key):return A[p,key][sl,None]
    raw=att[:,:,:s.W]*span[:,None]
    w=b.self_attn.o_proj.weight
    def write(z,r):return t.nn.functional.linear(z,w[:,128*r:128*(r+1)])
    def gather(r):return (raw[:,r:r+1]@prefix[1][c,r//16])[:,0]
    natural=gather(head);base=write(natural,head);size=length(base)
    def match(z,r,n):
        x=z*(n/length(write(z,r)))[:,None]
        err=float(((length(write(x,r))-n).abs()/n.clamp_min(1e-8)).max());assert err<.0001,err;tr['equal']=max(tr['equal'],err)
        return x
    def swap(key,r):
        src=A[key][c];m=A['size'];i=A['start']
        u=((ar(s.W)[None]-i[c,None])/(m[c,None]-1).clamp_min(1)).clamp(0,1)
        v=i[src,None]+t.where(m[c,None]==1,.5,u)*(m[src,None]-1)
        pool=prefix[1][:,r//16]
        x=pool[src[:,None],v.floor().long()];y=pool[src[:,None],v.ceil().long()]
        return (raw[:,r:r+1]@(x+(y-x)*(v-v.floor())[:,:,None]))[:,0]
    y=t.where(f('-'),0.,natural)
    # R restores the native name contribution from the clean pass, including its selection.
    y=t.where(f('R'),A['clean',j][c],y)
    alt=gather(ctrl);dc=t.where(f('c'),-match(alt,ctrl,size),0.)
    for key in 'ABS':
        u=swap(key,head);y=t.where(f(key),match(u,head,size),y)
        if key!='S':
            y=t.where(A['flags']['raw'+key][sl,None],u,y)
    dx=write(y-natural,head)
    for key in 'AB':
        du=swap(key,ctrl)-alt
        # Control amount for corresponding source, computed on current receiver.
        goal=length(write(match(swap(key,head),head,size)-natural,head))
        dc=t.where(f(key.lower()),match(du,ctrl,goal),dc)
    change=write(dc,ctrl)
    out[:,0,128*head:128*(head+1)]+=y-natural
    out[:,0,128*ctrl:128*(ctrl+1)]+=dc
    tr['h'+str(j)].append(cpu(t.cat([t.stack([raw[:,head].sum(-1),size,length(dx),length(change)],1),(base+dx+change)@(A['proj']*A['gamma']).T],1)))
def cache_native(A,j,p,prefix,Q,rot):
    head=6 if j==26 else 22
    q=Q.view(-1,1,32,128).transpose(1,2)
    cs=tuple(v[0,p,None]for v in rot)
    q,_=apply_rotary_pos_emb(q,q,*cs)
    score=(q[:,head]@prefix[0][:,head//16].transpose(-1,-2)).squeeze(1)/128**.5
    att=score.masked_fill(ar(s.W)[None]>p[:,None],-t.inf).softmax(-1)
    A['clean',j]=((att*A['span'])[:,None]@prefix[1][:,head//16])[:,0]
def intervene(b,j,sl,A,z,raw,tr):
    c=A['base'][sl];pick=A['teams'][c].flatten(1);x=z[:,0];ix=ar(len(x))[:,None]
    def flag(*keys):
        r=A['flags'][keys[0]][sl]
        for k in keys[1:]:r=r|A['flags'][k][sl]
        return r[:,None]
    pre,u=raw[:,0].chunk(2,-1);pre=pre[ix,pick];g=t.nn.functional.silu(pre);u=u[ix,pick]
    a=x[ix,pick];e=float(abs(a-g*u).max());assert e<.01;tr['gateErr']=max(tr['gateErr'],e)
    w=b.mlp.down_proj.weight.T
    def norm(val,ind):return length((val[:,None]@w[ind]).squeeze(1))
    y=a.clone();clean=A['z'][c[:,None],pick]
    for m,k in enumerate('PIC'):
        h=slice(8*m,8*m+8);alt=slice(24+8*m,32+8*m)
        remove=flag('drop'+k,'dropAll','restoreP','restoreI','restoreC','replayAll')
        if m<2:remove=remove|flag('dropPI')
        if k=='I':remove=remove|flag('freeA','freeB')
        y[:,h]=t.where(remove,0.,a[:,h])
        y[:,h]=t.where(flag('restore'+k,'replayAll','offRestore','fixA','fixB'),clean[:,h],y[:,h])
        take=flag('ctrl'+k)
        goal=norm(a[:,h],pick[:,h])
        change=a[:,alt]*(goal/norm(a[:,alt],pick[:,alt]))[:,None]
        y[:,alt]=t.where(take,a[:,alt]-change,a[:,alt])
        err=float(t.where(take[:,0],abs(norm(y[:,alt]-a[:,alt],pick[:,alt])-goal)/goal,0.).max())
        assert err<.0001,err;tr['matchErr']=max(tr['matchErr'],err)
    y[:,16:17]=t.where(flag('zero'),0.,y[:,16:17])
    x[ix,pick]=y
    tr['unit'].append(cpu(t.stack([g,u,a,y],1)))
def observe(A,tr,key,h,norm=False):
    h=h[:,0].float()
    x=h@(A['proj']*A['gamma']).T
    if norm:x=t.cat([x,h.square().mean(-1,keepdim=True)],1)
    tr[key].append(cpu(x))
@t.no_grad()
def work(doc):
    tok=Tokenizer.from_file(str(s.folder/'tokenizer.json'))
    cache=cache_weights()
    def take(v):return s.load(v) if isinstance(v,str)else v.cuda().float()
    doc['rows0']=doc['rows'];ids,ref,index=make(doc);seq=[doc['seq'][i] for i in ref]
    x,p=runner.inputs(seq);W=s.W
    A=prepare(doc,ids,ref,index);data=doc['rows'];N=len(data);base=A['base']
    active=np.arange(N);native=ar(len(x));pos=p[base]
    A['none']=gpu([False]*len(data))
    tr=dict(attention=0.,mixErr=0.,gateErr=0.,matchErr=0.,equal=0.,h26=[],h29=[],unit=[],entry=[],end=[])
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    s.rot=tuple(z[:,:W]for z in rot)
    for j in range(26,37):
        for mod in ('att','mlp'):tr[mod+str(j)]=[]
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
                if j in (26,29):cleanQ=b.self_attn.q_proj(b.input_layernorm(x[native,p]))
                for i in range(0,len(x),32):
                    past=Cache();u=x[i:i+32];hooks=[];sl=slice(i,i+len(u));buf=[]
                    try:u.copy_(b(u,position_embeddings=s.rot,past_key_values=past,use_cache=False))
                    finally:
                        for hook in hooks:hook.remove()
                    mem.append(past.full)
                prefix=tuple(t.cat(a)for a in zip(*mem));del mem,past
                if j in (26,29):cache_native(A,j,p,prefix,cleanQ,rot)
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
                if not step and 26<=j<=36:
                    if j==26:observe(A,tr,'entry',h)
                    hooks.append(b.self_attn.o_proj.register_forward_hook(lambda m,args,o:observe(A,tr,'att'+str(j),o)))
                    hooks.append(b.mlp.down_proj.register_forward_hook(lambda m,args,o:observe(A,tr,'mlp'+str(j),o)))
                    if j==36:hooks.append(b.post_attention_layernorm.register_forward_pre_hook(lambda m,args:observe(A,tr,'end',args[0],True)))
                if not step and j in (26,29):
                    hooks.append(b.self_attn.q_proj.register_forward_hook(lambda m,args,o:grab.append(o[:,0])))
                    hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:attention(b,j,sl,grab.pop(),past,prefix,valid[sl],emb,A,args[0],tr)))
                if not step and j==36:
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
            duo=np.array([doc['cases'][d['case']]['duo']for d in data])
            code=np.array(doc['codes']).flatten()
            vocab=np.unique(want+ids[:,0].tolist()+duo.flatten().tolist()+code.tolist())
            scores=cpu(s.net.model.norm(last)@s.load('lm_head.weight',vocab.tolist()).T)
            assert np.max(abs(scores[np.arange(len(data)),np.searchsorted(vocab,ids[:,0])]-vals[:,0]))<.01
            for j,r in enumerate(data):
                val=float(scores[j,np.searchsorted(vocab,want[j])]);k=int(ids[j,0]==want[j])
                r.update(colors55=scores[j,np.searchsorted(vocab,code)].tolist(),duo=duo[j].tolist(),dlogit=scores[j,np.searchsorted(vocab,duo[j])].tolist(),score=val,target=want[j],competitor=int(ids[j,k]),margin=val-float(vals[j,k]))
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
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4801);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4801,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
