"""Recompute first-step measurements and continue each distinct verified native prefix."""
from contextlib import redirect_stdout
from functools import partial
import os
import time
from unittest.mock import patch
import numpy as np
from b39_colour_continuation import D,R,ROOT,FILES,read,rows,save,file_sha,digest,checked_dir,write_rows

def collect():
    cfg=read(D/'protocol.json');registration=read(D/'registration.json')
    assert registration['state']=='running' and digest(cfg)==read(D/'preflight.json')['plan_sha256']
    assert all(file_sha(ROOT/name)==h for name,h in cfg['analysis']['selection']['versions'].items())
    assert file_sha(D/'questions.jsonl')==cfg['dataset']['content_sha256']
    checked_dir(D,2*2**30,operation='首步 B39 干预的 32 步自然续文')
    scratch=checked_dir(D/'tmp',150*2**20,operation='本轮本地运行缓存')
    for env,name in [('TMP',''),('TEMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:
        os.environ[env]=str(scratch/name)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot,progress
    from b39_continuation_arms import load_arms,replay
    qs=rows(D/'questions.jsonl');opts=read(R/FILES['native'][0]/'protocol.json')['analysis']['selection']
    ctrl,groups,nom=load_arms()
    start=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Snapshot and storage check; 0/78 prompts; verified parent receipts, 12x64 BF16. Loading CUDA model.',flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                eos=m.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
                assert all(m.tok.encode(q['prompt'],add_special_tokens=False)==q['input_ids'] for q in qs)
                raw_dir=R/FILES['overlap'][0]
                with np.load(raw_dir/'historical-native.npz',allow_pickle=False) as raw:
                    ix={v:i for i,v in enumerate(raw['ids'].tolist())}
                    known={k:raw[k] for k in ('a','y','post')}
                choices=opts['choices'];first={};branches={}
                triangle=t.ones(64,64,dtype=t.bool,device='cuda').tril()
                for step in range(32):
                    checked_dir(D,256*2**20,operation='逐步自然续文')
                    targets=[(i,None,[]) for i in range(len(qs))] if step==0 else [(b['index'],k,b['ids']) for k,b in branches.items() if not b['ended']]
                    if not targets:break
                    chunks=[];tick=time.monotonic()
                    for off in range(0,len(targets),12):
                        active=targets[off:off+12];items=active+[active[-1]]*(12-len(active))
                        ids=t.full((12,64),m.tok.pad_token_id,dtype=t.long,device='cuda');mask=t.zeros_like(ids,dtype=t.bool)
                        for i,(j,key,prefix) in enumerate(items):
                            seq=qs[j]['input_ids']+prefix;assert len(seq)<=64
                            ids[i,-len(seq):]=t.tensor(seq,device='cuda');mask[i,-len(seq):]=True
                        chunks.append(dict(items=items,n=len(active),x=m.decoder.embed_tokens(ids).cpu(),mask=mask,pos=(mask.cumsum(-1)-1).masked_fill(~mask,0)))
                    for layer in range(40):
                        with m.block(layer) as l:
                            for c in chunks:
                                x=c['x'].cuda();q,k,v=m.qkv(l,x,m.rope(x,c['pos']))
                                z=m.attention(l,q,k,v,c['mask'][:,None,None,:]&triangle).reshape_as(x)
                                post=x+l.self_attn.o_proj(z);h=l.post_attention_layernorm(post)
                                gate=l.mlp.gate_proj(h);up=l.mlp.up_proj(h);a=l.mlp.act_fn(gate)*up
                                y=post+l.mlp.down_proj(a)
                                if layer==39 and step==0:
                                    qq=[qs[idx] for idx,_,_ in c['items']]
                                    ii=[ix[r['parents']['overlap']] for r in qq]
                                    exact=np.ones(12,dtype=bool)
                                    for name,xv in [('a',a),('post',post),('y',y)]:
                                        equal=(xv[:,-1].contiguous().view(t.uint16).cpu().numpy()==known[name][ii]).all(axis=1)
                                        exact &=equal
                                    checks=replay(m,l,qq,a[:,-1],post[:,-1],y[:,-1],choices,ctrl,groups,nom)
                                    for i,r in enumerate(qq[:c['n']]):
                                        states=checks[i];assert states.keys()==r['arms'].keys()
                                        first[r['case_id']]=dict(exact=bool(exact[i]),arms=states)
                                        for name,arm in states.items():
                                            if not (exact[i] and arm['verified']):continue
                                            ti=arm['top'];key=(c['items'][i][0],ti)
                                            if key not in branches:
                                                branches[key]=dict(index=key[0],case_id=r['case_id'],first=ti,ids=[ti],ended=ti in eos,steps=[])
                                c['x']=y.cpu() if layer<39 else y[:,-1].contiguous().cpu()
                        if layer in (0,19,39):
                            progress(f'greedy {step+1}/32, {len(targets)} prefixes',layer+1,40,tick,m)
                    if step==0:
                        save(D/'first-step.json',first)
                        assert len(first)==78
                    else:
                        for c in chunks:
                            zz=m.logits(c['x'].cuda());top=zz.argmax(-1)
                            value=zz.gather(1,top[:,None])[:,0].float();zz.scatter_(1,top[:,None],float('-inf'))
                            second=zz.argmax(-1);score=zz.gather(1,second[:,None])[:,0].float()
                            for i,(j,key,_) in enumerate(c['items'][:c['n']]):
                                b=branches[key];ti=int(top[i]);b['ids'].append(ti);b['ended']=ti in eos
                                b['steps'].append([ti,float(value[i]),int(second[i]),float(score[i])])
                    print(f'Finished step {step+1}/32, EOS {sum(b["ended"] for b in branches.values())}/{len(branches)}, total elapsed {time.monotonic()-start:.1f}s.',flush=True)
                    if not branches:break
                    if step%4==0:
                        write_rows(D/'partial.jsonl',branches.values())
                for b in branches.values():
                    seq=b['ids'][:-1] if b['ended'] else b['ids']
                    b['text']=m.tok.decode(seq,skip_special_tokens=False)
                    b['pieces']=[m.tok.decode([i],skip_special_tokens=False) for i in b['ids']]
                    b['offsets']=[len(m.tok.decode(seq[:i],skip_special_tokens=False)) for i in range(len(seq)+1)]
                write_rows(D/'branches.jsonl',branches.values())
                save(D/'capture.json',dict(run=registration['id'],weights=cfg['acquisition']['model_snapshot'],tokenizer=cfg['acquisition']['tokenizer_sha256'],eos=sorted(eos),cap=32,n_questions=len(first),n_branches=len(branches),ended=sum(b['ended'] for b in branches.values()),elapsed=time.monotonic()-start))
                print('Saved IDs, selected/runner-up logits and decoded text for',len(branches),'unique prompt/first-token branches.',flush=True)
            finally:m.close()
