"""B26/H6 B29/H22 -> B36/9884 -> free answer. P4799 replay engine."""
from p4800_lock import *
from p4795_heads import *
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
def length(x):return x.norm(dim=-1).clamp_min(1e-12)
def arms():
    out={'natural':'00','AA':'AA','BB':'BB','SS':'SS'}
    for key in 'AB':
        for name in ['team','active','full','resetGate','resetUp','block']:
            out[name+key]=key+key
    return out
def make(doc):
    b=stage_rows('base');sel=doc['receivers'];ids=[v['seq']for v in sel]
    ref=list(dict.fromkeys(ids+[v[k]for v in sel for k in 'ABS']));index={v:i for i,v in enumerate(ref)}
    doc['cases']=[dict(expected=b[i]['tokens'],duo=[b[r[z]]['tokens'][0]for z in 'AB'])for i,r in zip(ids,sel)]
    doc['rows']=[dict(seq=i,case=c,base=c,arm=k,path=path,tokens=[],logit=[],lp=[],rival=[],text='',stop=None)for c,i in enumerate(ids)for k,path in arms().items()]
    return ids,ref,index
def prepare(doc,ids,ref,index):
    rows=doc['rows'];sp=[doc['spans'][i]for i in ref]
    assert all(l==list(range(l[0],l[-1]+1))for l in sp)
    units=doc['groups']['36']['sel'];assert units[0]==9884
    ctrl=doc['groups']['36']['ctrl'][0];assert ctrl==1799
    with np.load(R/'base/raw36_0.npz')as f:
        assert f['units'][:16].tolist()==units
        A={key:gpu(f[key][ids,:16])for key in ['gate','up','z']}
    A.update(base=gpu([r['base']for r in rows]),span=gpu([[i in l for i in range(s.W)]for l in sp]),size=gpu([len(l)for l in sp]),start=gpu([l[0]for l in sp]),
        flags={key:gpu([r['arm']==key for r in rows])for key in arms()},pick=gpu(units),ctrl=ctrl,
        gamma=s.load('model.layers.36.post_attention_layernorm.weight'),proj=s.load('model.layers.36.mlp.gate_up_proj.weight',[9884,9884+13696]))
    for k in 'ABS':A[k]=gpu([index[r[k]] for r in doc['receivers']])
    for j in [0,1]:
        for k in '-RABScab':A[j,k]=gpu([v['path'][j]==k for v in rows])
    with np.load(R/'route/trace.npz')as t0:
        z=t0['unit'][:,3]
    v=stage_rows('route')
    for key in 'AB':A['before'+key]=gpu(z[[i for i,x in enumerate(v)if x['arm']==key+key]])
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
            y=t.where(A['flags'].get('raw'+key,A['none'])[sl,None],u,y)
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
    c=A['base'][sl];pick=A['pick'];x=z[:,0];ctrl=A['ctrl']
    def flag(*keys):
        r=A['flags'].get(keys[0],A['none'])[sl]
        for k in keys[1:]:r=r|A['flags'].get(k,A['none'])[sl]
        return r
    pre,u=raw[:,0].chunk(2,-1);pre=pre[:,9884];g=t.nn.functional.silu(pre);u=u[:,9884]
    a=x[:,9884].clone();e=float(abs(a-g*u).max());assert e<.01;tr['gateErr']=max(tr['gateErr'],e)
    w=b.mlp.down_proj.weight
    x[:,pick]=t.where(flag('offGroup','groupA','groupB')[:,None],A['z'][c],x[:,pick])
    y=x[:,9884]
    y=t.where(flag('zero','offZero','zeroA','zeroB'),0.,y)
    y=t.where(flag('offFix','fixA','fixB'),A['z'][c,0],y)
    y=t.where(flag('offGate','gateA','gateB'),A['gate'][c,0]*u,y)
    y=t.where(flag('offUp','upA','upB'),g*A['up'][c,0],y)
    co=x[:,ctrl].clone()
    x[:,ctrl]=t.where(flag('zeroCtrl'),co-t.where(co<0,-1.,1.)*abs(a)*w[:,9884].norm()/w[:,ctrl].norm(),co)
    for key in 'AB':y=t.where(flag('block'+key),A['before'+key][c],y)
    x[:,9884]=y
    tr['unit'].append(cpu(t.stack([pre,g,u,a,y,(y-a)*w[:,9884].norm(),abs(x[:,ctrl]-co)*w[:,ctrl].norm(),abs(a)*w[:,9884].norm()],1)))
def observe(A,tr,key,h,norm=False):
    h=h[:,0].float()
    x=h@(A['proj']*A['gamma']).T
    if norm:x=t.cat([x,h.square().mean(-1,keepdim=True)],1)
    tr[key].append(cpu(x))
def candidates(doc,A,b,clean):
    train=[c for c,r in enumerate(doc['receivers'])if r['category']=='legacy']
    W=b.mlp.down_proj.weight
    coeff=(A['proj']*A['gamma'])@W
    scale=clean[train].std(0);rms=clean[train].square().mean(0).sqrt()
    metric=coeff.abs()*scale
    gate=metric[0].topk(8).indices
    rank=metric[1].clone();rank[gate]=-1
    up=rank.topk(8).indices
    group=t.cat([gate,up])
    score=t.stack([scale,rms,W.norm(dim=0)],1).clamp_min(1e-10).log()
    D=t.cdist(score[group],score)
    D[:,group]=1e8
    controls=[]
    for row in D:
        k=int(row.argmin());controls.append(k);D[:,k]=1e8
    chosen=t.cat([group,gpu(controls)])
    A['sel']=chosen;A['clean34']=clean
    np.savez(s.out/'nomination.npz',coeff=cpu(coeff),scale=cpu(scale),rms=cpu(rms),directions=cpu(W.norm(dim=0)),train=train,pick=cpu(chosen))
    write(s.out/'teams.json',dict(gate=cpu(gate).tolist(),up=cpu(up).tolist(),ctrl=controls,train=train,hash=sha(s.out/'nomination.npz')))
    print('frozen B34',cpu(chosen).tolist(),flush=True)
def change34(b,sl,A,tr,inp):
    x=inp[:,0];c=A['base'][sl];sel=A['sel'];ref=A['clean34'][c];w=b.mlp.down_proj.weight
    def on(prefix):
        return (A['flags'][prefix+'A'][sl]|A['flags'][prefix+'B'][sl])[:,None]
    difference=ref-x;orig=x[:,sel]
    move=difference[:,sel]
    norm=lambda dx,ids:length(t.nn.functional.linear(dx,w[:,ids]))
    goal=norm(move[:,:16],sel[:16])
    alt=move[:,16:]*(goal/norm(move[:,16:],sel[16:]))[:,None]
    delta=t.zeros_like(x)
    delta[:,sel[:16]]=t.where(on('team')|on('block'),move[:,:16],0.)
    delta[:,sel[:8]]+=t.where(on('resetGate'),move[:,:8],0.)
    delta[:,sel[8:16]]+=t.where(on('resetUp'),move[:,8:16],0.)
    delta[:,sel[16:]]=t.where(on('active'),alt,0.)
    delta=t.where(on('full'),difference,delta)
    x+=delta
    tr['source'].append(cpu(t.stack([orig,x[:,sel],ref[:,sel]],1)))
    tr['size'].append(cpu(t.stack([goal,norm(x[:,sel[16:]]-orig[:,16:],sel[16:])],1)))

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
    tr=dict(attention=0.,mixErr=0.,gateErr=0.,matchErr=0.,equal=0.,h26=[],h29=[],source=[],size=[],unit=[],entry=[],end=[])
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
                mem=[];zs=[]
                if j in (26,29):cleanQ=b.self_attn.q_proj(b.input_layernorm(x[native,p]))
                for i in range(0,len(x),32):
                    past=Cache();u=x[i:i+32];hooks=[];sl=slice(i,i+len(u));buf=[]
                    if j==34:hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:zs.append(args[0][ar(len(u)),p[sl]])))
                    try:u.copy_(b(u,position_embeddings=s.rot,past_key_values=past,use_cache=False))
                    finally:
                        for hook in hooks:hook.remove()
                    mem.append(past.full)
                prefix=tuple(t.cat(a)for a in zip(*mem));del mem,past
                if j==34:candidates(doc,A,b,t.cat(zs))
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
                if not step and j==34:
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:change34(b,sl,A,tr,args[0])))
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
            vocab=np.unique(want+ids[:,0].tolist()+duo.flatten().tolist())
            scores=cpu(s.net.model.norm(last)@s.load('lm_head.weight',vocab.tolist()).T)
            assert np.max(abs(scores[np.arange(len(data)),np.searchsorted(vocab,ids[:,0])]-vals[:,0]))<.01
            for j,r in enumerate(data):
                val=float(scores[j,np.searchsorted(vocab,want[j])]);k=int(ids[j,0]==want[j])
                r.update(duo=duo[j].tolist(),dlogit=scores[j,np.searchsorted(vocab,duo[j])].tolist(),score=val,target=want[j],competitor=int(ids[j,k]),margin=val-float(vals[j,k]))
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
    verify(R/'lock.json');verify(R/'post.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'test.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4800);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4800,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    stage='relay';go('glm')
