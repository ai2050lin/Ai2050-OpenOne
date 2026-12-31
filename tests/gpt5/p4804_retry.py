"""Frozen B20–25 last-query interventions. Exact source selection, native blocks, free continuation."""
from p4804_lock import *
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
from transformers.models.glm.modeling_glm import apply_rotary_pos_emb
import traceback,platform,psutil,os
MAX=20
arms='natural cut matched restore state stateCut query queryCut other otherCut otherV peer rep word drop25 drop35 dropBoth rescue25 rescue35 rescueG rescueU rescueBoth replay unitCtrl'.split()
def make(d):
    b=data('base');cases=d['cases'];rows=[]
    for c,r in enumerate(cases):
        if d['rows'][r['seq']]['obj']%2!=part:continue
        r['expected']=b[r['seq']]['tokens']
        for a in arms:
            source='other'if a.startswith('other')else a
            if r.get(source,0)<0:continue
            rows.append(dict(seq=r['seq'],case=c,arm=a,tokens=[],logit=[],lp=[],rival=[],text='',stop=None))
    ids=sorted(set(r['seq']for r in rows));ix={k:i for i,k in enumerate(ids)}
    for r in rows:r['base']=ix[r['seq']]
    d['rows']=rows
    return ids,ids,None
def prepare(doc,ids,ref,index):
    rows=doc['rows'];cases=doc['cases'];n=len(doc['seq'])
    f=np.load(R/'base/trace.npz')
    def pick(r):
        a=r['arm'];key='other'if a.startswith('other')else a if a in ['peer','rep','word']else 'alt'
        return cases[r['case']][key]
    A=dict(base=gpu([r['base']for r in rows]),seq=gpu([r['seq']for r in rows]),don=gpu([pick(r)for r in rows]),
           mask=gpu([[i in m for i in range(s.W+1)]for m in doc['spans']]),state=gpu(f['h20'][2]),
           flags={k:gpu([r['arm']==k for r in rows])for k in arms})
    for j in (25,35):
        u=doc['units'][str(j)];ix=u['ids']+u['ctrl'];A[j]=gpu(ix)
        A['gu'+str(j)]=gpu(f['gu'+str(j)][:,ix+[13696+i for i in ix]])
    for j in range(20,26):
        l=str(j);u=doc['heads'][l];ix=u['heads']+u['controls']
        A['h'+l]=gpu(ix);A['Q'+l]=gpu(f['q'+l].reshape(n,32,128)[:,ix])
        A['nm'+l]=gpu(f['name'+l][:,ix])
        # Only object tokens are read from this padded table.
        for k in ['k','v']:A[k+l]=gpu(f[k+l][:,:,:s.W])
    return A
def flags(A,sl,*keys):
    f=A['flags'][keys[0]][sl]
    for x in keys[1:]:f=f|A['flags'][x][sl]
    return f
def attend(A,j,sl,pp,emb,valid,past,q,buf,tr,mod):
    n=len(q);l=str(j);heads=A['h'+l];kv=heads//16
    i=A['seq'][sl];don=A['don'][sl];ms=A['mask'][i];assert ms.shape==valid.shape
    q=q.view(n,32,128)[:,heads];k,v=[x[:,kv]for x in past.full]
    def calc(q,k,v):
        rot,_=apply_rotary_pos_emb(q[:,:,None],q[:,:,None],*emb)
        logits=(rot@k.transpose(2,3)).squeeze(2)/128**.5
        w=logits.masked_fill(~valid[:,None],-t.inf).softmax(-1)
        nm=w*ms[:,None]
        return ((w[:,:,None]@v).squeeze(2),(nm[:,:,None]@v).squeeze(2),nm.sum(-1))
    actual=buf[:,0].reshape(n,32,128)
    base,orig,bm=calc(q,k,v)
    er=float(abs(base-actual[:,heads]).max());tr['headErr']=max(er,tr['headErr']);assert er<.01,er
    def f(*names):return flags(A,sl,*names)[:,None,None]
    test=q.clone();test[:,:2]=t.where(f('query','queryCut'),A['Q'+l][don,:2],q[:,:2])
    # Foreign object keys and values affect only the two frozen heads, not other GQA users.
    for z,st,names in [(k,'k',['other','otherCut']),(v,'v',['other','otherCut','otherV','peer','word'])]:
        m=f(*names)[:,:,:,None]&ms[:,None,:-1,None]
        z[:,:2,:-1]=t.where(m,A[st+l][don][:,kv[:2]],z[:,:2,:-1])
    full,nm,mass=calc(test,k,v)
    w=mod.weight.T.view(32,128,4096)[heads]
    def out(x,h=0):return x.reshape(n,256)@w[h:h+2].reshape(256,-1)
    size=out(orig[:,:2]).norm(dim=1)
    alt=out(orig[:,2:],2).norm(dim=1)
    assert float(alt.min())>0
    change=orig[:,2:]*(size/alt)[:,None,None]
    ratio=(out(change,2).norm(dim=1)-size).abs()/size.clamp_min(1e-12)
    er=float(ratio.max());assert er<.001,er;tr['matchErr']=max(tr['matchErr'],er)
    cut=f('cut','stateCut','queryCut','otherCut','rescue25','rescue35','rescueU','rescueG','rescueBoth','restore','rep')
    delta=t.where(f('query','queryCut','other','otherCut','otherV','peer','word'),full[:,:2]-base[:,:2],0.)
    delta=delta-t.where(cut,nm[:,:2],0.)
    back=t.where(f('restore'),A['nm'+l][i,:2],t.where(f('rep'),A['nm'+l][don,:2],0.))
    delta=delta+back
    actual[:,heads[:2]]=actual[:,heads[:2]]+delta
    actual[:,heads[2:]]=actual[:,heads[2:]]-t.where(f('matched'),change,0.)
    tr['mass'+l].append(cpu(t.stack([bm,mass],1)))
    tr['edge'+l].append(cpu(t.stack([orig[:,:2],nm[:,:2],delta],1)))
def units(A,j,sl,raw,buf,tr,mod):
    l=str(j);p=A[j];i=A['seq'][sl]
    g,u=[a[:,0,p]for a in raw.chunk(2,-1)]
    x=buf[:,0];z=x[:,p];g=t.nn.functional.silu(g)
    er=float(abs(g*u-z).max());assert er<.01;tr['gateErr']=max(er,tr['gateErr'])
    gg,uu=A['gu'+l][i].chunk(2,-1);gg=t.nn.functional.silu(gg)
    def f(*k):return flags(A,sl,*k)[:,None]
    new=t.where(f('drop'+l,'dropBoth'),0.,z)
    new=t.where(f('rescue'+l,'rescueBoth','replay'),gg*uu,new)
    new=t.where(f('rescueG'),gg*u,t.where(f('rescueU'),g*uu,new))
    x[:,p[:64]]=new[:,:64]
    w=mod.weight.T[p]
    a=(z[:,:64]@w[:64]).norm(dim=1)
    b=(z[:,64:]@w[64:]).norm(dim=1)
    alt=z[:,64:]*(a/b)[:,None];err=float(((alt@w[64:]).norm(dim=1)-a).abs().div(a).max())
    tr['unitErr']=max(err,tr['unitErr']);assert err<.001
    x[:,p[64:]]=z[:,64:]-t.where(f('unitCtrl'),alt,0.)
    tr['unit'+l].append(cpu(t.stack([g,u,z,x[:,p]],1)))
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
    tr=dict(headErr=0.,gateErr=0.,matchErr=0.,unitErr=0.,unit25=[],unit35=[])
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    s.rot=tuple(z[:,:W]for z in rot)
    for j in range(20,26):
        for mod in ('edge','mass'):tr[mod+str(j)]=[]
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

                if j<20:
                    kv[j]=(tuple(z.cpu()for z in prefix),tuple(z[native,:,p][:, :,None].cpu()for z in prefix))
                    if j==19:
                        last=x[base,pos][:,None].clone()
                        swap=flags(A,slice(None),'state','stateCut')
                        last[swap,0]=A['state'][A['don'][swap]]
                    if j in (6,13,19,25):progress(12+j//2,'prefix B'+str(j))
                    b.to_empty(device='meta');continue
            else:
                saved,tail=kv.pop(j)
                prefix=tuple(z.cuda()for z in saved)
                if step==1 and j<20:source=cpu(cur)
                else:source=previous
            more=[]
            for start in range(0,len(cur),160):
                sl=slice(start,start+160);c=cur[sl];h=last[sl]
                pp=curpos[sl];emb=tuple(z[0,pp+step,None] for z in rot)
                src=tuple(z[c]for z in prefix)
                if step:src=tuple(t.cat([a,d[source[sl]].cuda()],dim=2)for a,d in zip(src,tail))
                past=Past(src);hooks=[];grab=[]
                if not step and 20<=j<=25:
                    qs=[]
                    hooks.append(b.self_attn.q_proj.register_forward_hook(lambda m,args,o:qs.append(o)))
                    hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:attend(A,j,sl,pp,emb,valid[sl],past,qs[0],args[0],tr,m)))
                if not step and j in (25,35):
                    hooks.append(b.mlp.gate_up_proj.register_forward_hook(lambda m,args,o:grab.append(o)))
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:units(A,j,sl,grab[0],args[0],tr,m)))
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
    verify(R/'lock.json');verify(R/'retry.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'test.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4804);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4804,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    part=int(sys.argv[1]);assert part in (0,1);stage='test'+str(part);go('glm')
