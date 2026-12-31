"""GLM single-unit and group ablation; never edit weights."""
from p4802_lock import *
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
ARMS=('natural n9562 n12412 n1409 trio shared all onlyT onlyC replay same cross wrong otherForm '
      'ctrl9562 ctrl12412 ctrl1409 ctrlT ctrlC ctrlAll att mlp both rescueG rescueU rescueZ rescueT rescueC attZ mlpZ').split()
def make(doc):
    b=out('base');sel=doc['receivers'];ids=[v['seq']for v in sel]
    doc['cases']=[dict(expected=b[i]['tokens'])for i in ids]
    doc['rows']=[dict(seq=r['seq'],case=c,base=c,arm=k,tokens=[],logit=[],lp=[],rival=[],text='',stop=None)for c,r in enumerate(sel)for k in ARMS if r.get(k,0)!=-1]
    return ids,ids,None
def prepare(doc,ids,ref,index):
    rows=doc['rows'];units=doc['units'];pick=units+doc['controls']
    with np.load(R/'base/native.npz')as f:
        A={k:gpu(f[k][:,pick])for k in ['gate','up','z']}
    A.update(base=gpu([r['case']for r in rows]),seq=gpu([r['seq']for r in rows]),pick=gpu(pick),
        flags={k:gpu([r['arm']==k for r in rows])for k in ARMS},
        gamma=s.load('model.layers.36.post_attention_layernorm.weight'),proj=s.load('model.layers.36.mlp.gate_up_proj.weight',units+[13696+i for i in units]))
    A['donor']=gpu([doc['receivers'][r['case']].get(r['arm'],r['seq'])for r in rows])
    return A
def flag(A,sl,*keys):
    val=A['flags'][keys[0]][sl]
    for k in keys[1:]:val=val|A['flags'][k][sl]
    return val[:,None]
def block(A,sl,key,y):
    f=flag(A,sl,key,key+'Z','both','rescueG','rescueU','rescueZ','rescueT','rescueC')
    y[:,0]=t.where(f,0.,y[:,0])
def intervene(b,j,sl,A,z,raw,tr):
    pick=A['pick'];x=z[:,0];c=A['seq'][sl]
    pre,u=raw[:,0].chunk(2,-1);g=t.nn.functional.silu(pre[:,pick]);u=u[:,pick]
    a=x[:,pick];e=float(abs(a-g*u).max());assert e<.01;tr['gateErr']=max(tr['gateErr'],e)
    w=b.mlp.down_proj.weight.T
    y=a.clone()
    # Apply each matched increment as a separate linear Down call to avoid loss in a - tiny_delta.
    extra=t.zeros_like(a[:,11:])
    def f(*names):return flag(A,sl,*names)
    for m,(drop,ctrl,start,end) in enumerate([('n9562','ctrl9562',0,1),('n12412','ctrl12412',1,2),('n1409','ctrl1409',2,3),('trio','ctrlT',0,3),('shared','ctrlC',3,11),('all','ctrlAll',0,11)]):
        h=slice(start,end);alt=slice(start+11,end+11)
        rm=f(drop,'replay','onlyT','onlyC') if drop=='all'else f(drop)
        y[:,h]=t.where(rm,0.,y[:,h])
        goal=(a[:,h]@w[pick[h]]).norm(dim=-1).clamp_min(1e-10)
        ctrlN=(a[:,alt]@w[pick[alt]]).norm(dim=-1).clamp_min(1e-12)
        change=a[:,alt]*(goal/ctrlN)[:,None]
        extra[:,h]=t.where(f(ctrl),-change,extra[:,h])
        diff=((extra[:,h]@w[pick[alt]]).norm(dim=-1)-goal).abs()/goal
        err=float(t.where(f(ctrl)[:,0],diff,0.).max())
        tr['matchErr']=max(tr['matchErr'],err);assert err<.0001,err
    clean=A['z'][c]
    for sel,key in [(slice(0,3),'T'),(slice(3,11),'C')]:
        y[:,sel]=t.where(f('only'+key,'rescue'+key),clean[:,sel],y[:,sel])
    for keys,v in [(('replay','rescueZ','attZ','mlpZ'),clean),(('rescueG',),A['gate'][c]*u),(('rescueU',),g*A['up'][c]),(('same','cross','wrong','otherForm'),A['z'][A['donor'][sl]])]:
        y[:,:11]=t.where(f(*keys),v[:,:11],y[:,:11])
    x[:,pick]=y
    A['extra']=extra@w[pick[11:]]
    tr['increment'].append(cpu(extra))
    tr['unit'].append(cpu(t.stack([pre[:,pick],g,u,a,y],1)))
def apply_extra(A,o):
    o[:,0].add_(A.pop('extra'))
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
    tr=dict(attention=0.,mixErr=0.,gateErr=0.,matchErr=0.,equal=0.,unit=[],increment=[],entry=[],end=[])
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

                for i in range(0,len(x),32):
                    past=Cache();u=x[i:i+32];hooks=[];sl=slice(i,i+len(u));buf=[]
                    try:u.copy_(b(u,position_embeddings=s.rot,past_key_values=past,use_cache=False))
                    finally:
                        for hook in hooks:hook.remove()
                    mem.append(past.full)
                prefix=tuple(t.cat(a)for a in zip(*mem));del mem,past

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
                if not step and j==doc['att']:
                    hooks.append(b.self_attn.o_proj.register_forward_hook(lambda m,args,o:block(A,sl,'att',o)))
                if not step and j==doc['mlp']:
                    hooks.append(b.mlp.down_proj.register_forward_hook(lambda m,args,o:block(A,sl,'mlp',o)))
                if not step and j==36:
                    hooks.append(b.mlp.gate_up_proj.register_forward_hook(lambda m,args,res:grab.append(res)))
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:intervene(b,j,sl,A,args[0],grab.pop(),tr)))
                    hooks.append(b.mlp.down_proj.register_forward_hook(lambda m,args,o:apply_extra(A,o)))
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
            code=np.array(doc['codes']).flatten()
            vocab=np.unique(want+ids[:,0].tolist()+code.tolist())
            scores=cpu(s.net.model.norm(last)@s.load('lm_head.weight',vocab.tolist()).T)
            assert np.max(abs(scores[np.arange(len(data)),np.searchsorted(vocab,ids[:,0])]-vals[:,0]))<.01
            for j,r in enumerate(data):
                val=float(scores[j,np.searchsorted(vocab,want[j])]);k=int(ids[j,0]==want[j])
                r.update(colors55=scores[j,np.searchsorted(vocab,code)].tolist(),score=val,target=want[j],competitor=int(ids[j,k]),margin=val-float(vals[j,k]))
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
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4802);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4802,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    stage='trial'
    if 'seal'in sys.argv:
        assert not(R/'retry.json').exists()
        write(R/'retry.json',links([R/'lock.json',R/'route/error.log',src/'p4802_retry.py',R/'retry.md']))
    else:
        verify(R/'retry.json');go('glm')
