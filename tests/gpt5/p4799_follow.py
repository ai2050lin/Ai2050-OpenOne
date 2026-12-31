"""Native GLM causal interventions, prompt last position only."""
from p4799_lock import *
from p4795_heads import *
from p4787_retry import cache_weights,Past,progress,logits
import traceback,platform,psutil,os
MAX=18
basic='natural off active replay wrong rawWrong wrongGate wrongUp mean rawMean reverse shuffle B38 both shared slot hue rest noName noTop noCtrl topOnly ctrlOnly noNameFix noTopFix noTopWrong topOnlyOff'.split()
def length(z):return z.norm(dim=-1).clamp_min(1e-10)
def make(doc):
    b=checked('base');ids=[i+u for i in doc['pairs']for u in (0,1)]
    supply=[a[k]for a in doc['info']for k in ('ss','sd')if a[k]!=None]
    ref=list(dict.fromkeys(ids+supply));index={i:j for j,i in enumerate(ref)}
    data=[]
    for c,i in enumerate(ids):
        keys='natural off unit0 keep0 keepMean keepWrong keepFlip keepCtrl keepOther keepOtherFlip restoreWrong0 restoreTrue0 mean0 wrong0 noName noName0 noNameOff0 B38 no0B38'.split()
        if doc['info'][c]['matched']:
            keys+=['intactVsd','intactVss','keepSD','removeSD','fixSD','removeSS','fixSS','addSS','addSD']
            for j in range(26,36):
                keys+=['only'+str(j),'skip'+str(j),'same'+str(j)]
        for key in keys:data.append(dict(seq=i,case=c,base=c,arm=key,tokens=[],logit=[],lp=[],rival=[],text='',stop=None))
    doc['cases']=[dict(expected=b[i]['tokens'])for i in ids];doc['rows']=data
    return ids,ref,index
def prepare(doc,ids,ref,index):
    data=doc['rows'];b=doc['rows'];spans=[doc['spans'][i]for i in ref]
    assert all(l==list(range(l[0],l[-1]+1))for l in spans)
    base=gpu([x['base']for x in data])
    A=dict(base=base,span=gpu([[k in l for k in range(s.W)] for l in spans]),length=gpu([len(l)for l in spans]),start=gpu([l[0]for l in spans]),
        flags={k:gpu([x['arm']==k for x in data])for k in set(x['arm']for x in data)})
    def srcs(k):return [a[k] if a[k]!=None else i for i,a in zip(ids,doc['info'])]
    for k in ('ss','sd'):A['src'+k]=gpu([index[h]for h in srcs(k)])
    for j in ('36','38'):
        with np.load(R/'base'/('raw'+j+'_0.npz'))as f:
            bank=f['z'][:,:16];assert f['units'][:16].tolist()==doc['groups'][j]['sel']
            A[j]=dict(pick=gpu(doc['groups'][j]['sel']),other=gpu(doc['groups'][j]['ctrl']),z=gpu(bank[ids]),gate=gpu(f['gate'][ids,:16]),up=gpu(f['up'][ids,:16]))
            if j=='36':
                for k in ('ss','sd','ds','dd'):A[k]=gpu(bank[srcs(k)])
                A['mean']=gpu(np.stack([bank[[t for t in range(172) if doc['rows0'][t]['family']!=doc['rows0'][i]['family']]].mean(0)for i in ids]))
    return A
def attention(b,j,sl,Q,past,prefix,valid,rot,A,out,tr,team):
    k,v=past.full;h=ar(32)//16
    q=Q.view(-1,1,32,128).transpose(1,2)
    q,_=apply_rotary_pos_emb(q,q,*rot)
    score=(q@k[:,h].transpose(-1,-2)).squeeze(2)/128**.5
    score=score.masked_fill(~valid[:,None],-t.inf)
    att=score.softmax(-1)
    whole=(att[:,:,None]@v[:,h]).squeeze(2)
    err=float((whole.flatten(1)-out[:,0]).abs().max());assert err<.01,err
    tr['attention']=max(tr['attention'],err)
    base=A['base'][sl];span=A['span'][base]
    mask=t.cat((span,t.zeros_like(span[:,:1])),1)[:,None]
    raw=((att*mask)[:,:,None]@v[:,h]).squeeze(2)
    def flag(k):return A['flags'].get(k,A['none'])[sl,None,None]
    def anyof(keys):
        r=flag(keys[0])
        for z in keys[1:]:r=r|flag(z)
        return r
    keep,ctrl=team['sel'],team['ctrl'];z=raw[:,keep]
    def norm(a,head):
        return length(t.nn.functional.linear(a,b.self_attn.o_proj.weight[:,head*128:(head+1)*128]))
    n=norm(z,keep)
    def match(a,head):
        u=a*(n/norm(a,head))[:,None]
        e=float((norm(u,head)/n-1).abs().max());assert e<1e-4,e;tr['equal']=max(tr['equal'],e)
        return u
    kill=anyof(['noName','topOnly','ctrlOnly','noNameFix','topOnlyOff','topVss','topVsd','noName0','noNameOff0'])
    delta=t.where(kill,-raw,0.)
    delta[:,keep]+=t.where(anyof(['topOnly','topOnlyOff'])[:,0],z,0.)
    sd=['intactVsd','keepSD','removeSD','fixSD','only'+str(j)]+['skip'+str(r)for r in range(26,36)if r!=j]
    ss=['intactVss','removeSS','fixSS','same'+str(j)]
    delta[:,keep]-=t.where(anyof(sd+ss)[:,0],z,0.)
    alt=match(raw[:,ctrl],ctrl)
    delta[:,ctrl]+=t.where(flag('ctrlOnly')[:,0],alt,t.where(flag('noCtrl')[:,0],-alt,0.))
    for key in ('ss','sd'):
        donor=A['src'+key][base]
        V=prefix[1][:,keep//16];sz=A['length'];first=A['start']
        pos=((ar(s.W)[None]-first[base,None])/(sz[base,None]-1).clamp_min(1)).clamp(0,1)
        pos=first[donor,None]+t.where(sz[base,None]==1,.5,pos)*(sz[donor,None]-1)
        x=V[donor[:,None],pos.floor().long()]
        y=V[donor[:,None],pos.ceil().long()]
        value=(att[:,keep:keep+1,:s.W]*span[:,None])@(x+(y-x)*(pos-pos.floor())[:,:,None])
        delta[:,keep]+=t.where(anyof(ss if key=='ss'else sd)[:,0],match(value[:,0],keep),0.)
    tr['heads'+str(j)].append(cpu(t.stack([(att[:,keep,:s.W]*span).sum(-1),n,norm(delta[:,keep],keep),norm(delta[:,ctrl],ctrl)],1)))
    out[:,0]+=delta.flatten(1)

def intervene(b,j,sl,A,z,raw,tr,groups):
    team=A[str(j)];pick,other,bank=[team[k] for k in ('pick','other','z')]
    c=A['base'][sl]
    def f(k):return A['flags'].get(k,A['none'])[sl,None]
    w=b.mlp.down_proj.weight
    def norm(a,ids):return length(t.nn.functional.linear(a,w[:,ids]))
    g,u=raw[:,0].chunk(2,-1);g=t.nn.functional.silu(g)
    x=z[:,0];a=x[:,pick];co=x[:,other]
    alt=bank[c^1];true=bank[c];n=norm(a,pick)
    er=float((g[:,pick]*u[:,pick]-a).abs().max());assert er<.01;tr['gateErr']=max(er,tr['gateErr'])
    def match(d,ids):
        m=d*(n/norm(d,ids))[:,None]
        e=float((norm(m,ids)/n-1).abs().max());tr['equal']=max(tr['equal'],e);assert e<1e-4,e
        return m
    actual=t.where(f('both'),0.,a)
    if j==38:actual=t.where((f('B38')|f('no0B38')),0.,actual)
    else:
        actual=t.where(f('off')|f('keep0')|f('keepMean')|f('keepWrong')|f('keepFlip')|f('keepCtrl')|f('keepOther')|f('keepOtherFlip'),0.,actual)
        actual=t.where(f('restoreWrong0')|f('restoreTrue0'),match(alt,pick),actual)
        actual=t.where(f('fixSD')|f('fixSS'),true,actual)
        actual=t.where(f('addSD'),match(A['sd'][c],pick),actual)
        actual=t.where(f('addSS'),match(A['ss'][c],pick),actual)
        one=actual[:,:1]
        one=t.where(f('unit0')|f('no0B38')|f('removeSD')|f('removeSS')|f('noNameOff0'),0.,one)
        one=t.where(f('keep0')|f('restoreTrue0')|f('noName0')|f('keepSD'),true[:,:1],one)
        one=t.where(f('keepFlip'),-true[:,:1],one)
        one=t.where(f('restoreWrong0'),0.,one)
        one=t.where(f('keepMean')|f('mean0'),A['mean'][c,:1],one)
        one=t.where(f('keepWrong')|f('wrong0'),alt[:,:1],one)
        actual[:,:1]=one
        mag=true[:,:1].abs()*w[:,pick[0]].norm()
        def other1(v,id):
            sign=t.where(v<0,-1.,1.)
            return sign*mag/w[:,id].norm()
        x[:,other[:1]]=t.where(f('keepCtrl'),other1(co[:,:1],other[0]),co[:,:1])
        actual[:,2:3]=t.where(f('keepOther')|f('keepOtherFlip'),t.where(f('keepOtherFlip'),-1.,1.)*other1(a[:,2:3],pick[2]),actual[:,2:3])
    x[:,pick]=actual
    tr['nodes'+str(j)].append(cpu(t.stack([g[:,pick],u[:,pick],a,actual,co,x[:,other]],1)))
    tr['norm'+str(j)].append(cpu(t.stack([n,norm(actual,pick),norm(x[:,other]-co,other)],1)))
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
    tr=dict(attention=0.,mixErr=0.,gateErr=0.,matchErr=0.,equal=0.,nodes36=[],nodes38=[])
    rot=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()(x,ar(W+MAX)[None])
    s.rot=tuple(z[:,:W]for z in rot)
    for j in range(26,36):tr['heads'+str(j)]=[]
    for j in (36,38):tr['norm'+str(j)]=[]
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
                if not step and 26<=j<36:
                    hooks.append(b.self_attn.q_proj.register_forward_hook(lambda m,args,o:grab.append(o[:,0])))
                    hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:attention(b,j,sl,grab.pop(),past,prefix,valid[sl],emb,A,args[0],tr,doc['heads'][str(j)])))
                if not step and j in (36,38):
                    hooks.append(b.mlp.gate_up_proj.register_forward_hook(lambda m,args,res:grab.append(res)))
                    hooks.append(b.mlp.down_proj.register_forward_pre_hook(lambda m,args:intervene(b,j,sl,A,args[0],grab.pop(),tr,doc['groups36']['sets'])))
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
    verify(R/'post.json');verify(R/'lock.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'test.json');assert describe(tag)==doc['model']
    s.cols=[[0]];s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir(exist_ok=True);assert not(s.out/"plan.json").exists();t.manual_seed(4799);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(model=tag,when=time.strftime('%F %T'),seed=4799,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,tr=s.tr.__version__,host=platform.node(),offline=True))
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
    stage='follow';go('glm')
