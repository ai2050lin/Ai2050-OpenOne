"""P4804. Native free-run with per-step access, based on P4792. Cache replay adapted from P4788."""
from p4804_panel import *
from p4667_run import s,t,runner,ar,cpu,gpu,Cache
from p4787_retry import cache_weights,Past,progress,logits
from research_models import run_serial
import traceback,platform,psutil,os
from p4795_heads import readout
MAX=20

def blank(row,arm):
    return dict(**row,arm=arm,tokens=[],logit=[],lp=[],rival=[],text='',stop=None,applied=[])
def design(doc):
    return [blank(r,'natural')for r in doc['rows']]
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
    attr=gpu([[k in row['attr']for k in range(W)]for row in doc['rows']]).float()
    errors=[];pfx=[]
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
            if not step:
                grab=[];parts=[]
                if j in (0,4,8,14,20,21,22,23,24,25,26,30,35,36,39):
                    nm=(mask[:,None]@x).squeeze(1)/mask.sum(1,keepdim=True)
                    traces['h'+str(j)]=cpu(t.stack([nm,(attr[:,None]@x).squeeze(1)/attr.sum(1,keepdim=True),x[ar(len(x)),p]]))
                    pfx.append(float((nm-nm[::3].repeat_interleave(3,0)).abs().max()))
            if step:
                order=parent if j<=target else later
                pp=earlypos if j<=target else pos
                prev=kv.pop(j)
            mem=[]
            for start in range(0,len(x),96 if step else 32):
                sl=slice(start,start+(96 if step else 32));h=x[sl];i=ar(len(h))
                hooks=[]
                if not step:
                    q=[];ix=p[sl]
                    if 20<=j<=25:
                        hooks.append(b.self_attn.q_proj.register_forward_hook(lambda m,args,o:q.append(o[i,ix])))
                        hooks.append(b.self_attn.o_proj.register_forward_pre_hook(lambda m,args:q.append(args[0][i,ix])))
                    if j in (25,35):
                        hooks.append(b.mlp.gate_up_proj.register_forward_hook(lambda m,args,o:grab.append(cpu(o[i,ix]))))
                        hooks.append(b.post_attention_layernorm.register_forward_pre_hook(lambda m,args:grab.append(cpu(args[0][i,ix]))))
                    past=Cache();att=None;emb=s.rot
                else:
                    ids=order[sl].cpu()
                    past=Past(tuple(v[ids].cuda()for v in prev))
                    pe=pp[sl];emb=tuple(z[0,pe+step,None,:]for z in rot)
                    att=t.cat([ar(W)[None]<=pe[:,None],t.ones(len(h),step,dtype=t.bool,device='cuda')],1)[:,None,None]
                try:h.copy_(b(h,position_embeddings=emb,past_key_values=past,attention_mask=att,use_cache=False))
                finally:
                    for hook in hooks:hook.remove()
                if not step and 20<=j<=25:
                    k,v=past.full
                    weight,w,e=readout(*[q[0],k,v,s.rot,ix,mask[sl],q[1]])
                    errors.append(e)
                    parts.append([cpu(z)for z in (q[0],q[1],w,weight,k,v)])
                mem.append(tuple(u.cpu()for u in past.full))
                del past
            if not step and parts:
                for k,tup in zip(['q','out','name','mass','k','v'],zip(*parts)):
                    traces[k+str(j)]=np.concatenate(tup)
            if not step and grab:
                traces['res'+str(j)]=np.concatenate(grab[::2])
                traces['gu'+str(j)]=np.concatenate(grab[1::2])
            if step:del prev
            kv[j]=tuple(t.cat(z).cpu()for z in zip(*mem));del mem
            b.to_empty(device='meta')
            if not step and j%8==7:progress(10+int(14*(j+1)/D),'prefill B'+str(j))
        if step==1:
            err=float((ref[ar(len(refs)),lens]-x[gpu(refs),0]).abs().max())
            checks.append(err);assert err<.1,err
            del ref
        last=x[ar(len(x)),0 if step else p]
        vals,ids,den=logits(last)
        if not step:
            assert max(pfx)<.01
            traces['prefixErrors']=pfx;traces['headErrors']=errors
            traces['top']=cpu(ids[:,:2])if t.is_tensor(ids)else ids[:,:2]
            traces['values']=vals[:,:2]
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

    write(s.out/'outputs.json',data)
    (s.out/'partial.json').unlink(missing_ok=True)
    np.savez(s.out/'trace.npz',**traces)
    write(s.out/'audit.json',dict(checks=checks,steps=step+1,n=len(data)))
def go(tag):

    verify(R/'seal.json')
    check_write(R,8<<30)
    assert tag=='glm'

    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    s.tag=tag;s.folder=MODELS[tag];s.out=R/stage
    doc=read(R/'panel.json');assert describe(tag)==doc['model']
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
    stage='base';go('glm')
