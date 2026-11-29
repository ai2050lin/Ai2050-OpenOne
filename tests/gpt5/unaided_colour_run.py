"""Original single-GPU BF16 inference; no demonstration, colour options, or context document."""
from contextlib import redirect_stdout
from functools import partial
import sys
import time
from unittest.mock import patch
import numpy as np
from unaided_colour_memory import D,ENTRY,ROOT,checked_dir,digest,file_sha,lines,read,save,write_lines
sys.path.insert(0,str(ROOT/'tests/glm5'))
from long_color_binding import checked_model_snapshot,progress
from real_object_color_atlas import logits_info

FIELDS=('embed','span_mean','before20','write20','after20','after39')

def collect():
    import torch as t
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    plan=read(D/'protocol.json');s=plan['analysis']['selection'];params=plan['acquisition']['generation']
    assert read(D/'registration.json')['state']=='running' and file_sha(ENTRY)==plan['entrypoint_sha256']
    assert file_sha(D/'questions.jsonl')==plan['dataset']['content_sha256'] and digest(plan)==read(D/'preflight.json')['plan_sha256']
    for n,h in s['dependencies'].items():
        assert file_sha(ROOT/n if '/' in n else ENTRY.with_name(n))==h
    qs=lines(D/'questions.jsonl');batch=params['batch'];width=params['width'];cap=params['max_new_tokens']
    checked_dir(D,3*2**30,operation='无档案物名提问前的 BF16 采集')
    start=time.monotonic();sample_count=len(qs)
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print(f'Validating local snapshot; 0/{sample_count} prompts, width {width}, single RTX 5080.',flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                eos=m.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
                tokens=[[] for _ in qs];ended=set();first={};files=[];tech=True
                triangle=t.ones(width,width,dtype=t.bool,device='cuda').tril()
                for step in range(cap):
                    active=[i for i in range(sample_count) if i not in ended]
                    if not active:break
                    chunks=[];started=time.monotonic()
                    for offset in range(0,len(active),batch):
                        idx=active[offset:offset+batch];padded=idx+[idx[-1]]*(batch-len(idx))
                        ids=t.full((batch,width),m.tok.pad_token_id,device='cuda',dtype=t.long)
                        valid=t.zeros_like(ids,dtype=t.bool);sites=[];spans=[]
                        for j,i in enumerate(padded):
                            seq=qs[i]['input_ids']+tokens[i];left=width-len(seq);assert left>=0
                            ids[j,left:]=t.as_tensor(seq,device='cuda');valid[j,left:]=True
                            sites.append([v+left for v in qs[i]['sites']]);spans.append([v+left for v in qs[i]['span']])
                        flat=m.decoder.embed_tokens(ids);ix=t.tensor(sites,device='cuda')
                        b=t.arange(batch,device='cuda')[:,None]
                        chunk=dict(idx=idx,x=flat.cpu(),valid=valid,ix=ix,fields={})
                        if step==0:
                            chunk['fields']['embed']=flat[b,ix].contiguous().cpu()
                            chunk['fields']['span_mean']=t.stack([flat[j,sp].float().mean(0) for j,sp in enumerate(spans)]).cpu()
                        chunks.append(chunk)
                    for bi in range(40):
                        with m.block(bi) as layer:
                            for c in chunks:
                                x=c['x'].cuda();valid=c['valid'];pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                                q,k,v=m.qkv(layer,x,m.rope(x,pos))
                                z=m.attention(layer,q,k,v,valid[:,None,None,:]&triangle).reshape_as(x)
                                post=x+layer.self_attn.o_proj(z)
                                write=layer.mlp(layer.post_attention_layernorm(post));y=post+write
                                if step==0 and bi in (20,39):
                                    ix=c['ix']
                                    if bi==20:
                                        c['fields']['before20']=post[b,ix].contiguous().cpu()
                                        c['fields']['write20']=write[b,ix].contiguous().cpu()
                                        c['fields']['after20']=y[b,ix].contiguous().cpu()
                                        tech=tech and t.equal(post[b,ix]+write[b,ix],y[b,ix])
                                    else:c['fields']['after39']=y[b,ix].contiguous().cpu()
                                c['x']=y.cpu() if bi<39 else y[:,-1].contiguous().cpu()
                        if bi in (0,7,15,23,31,39):
                            progress(f'greedy step {step+1}/{cap}, {len(active)} active',bi+1,40,started,m)
                    for j,c in enumerate(chunks):
                        logits=m.logits(c['x'].cuda());tops=logits.argmax(-1).tolist()
                        if step==0:
                            scores=logits_info(logits,s['choices'])
                            restored=m.logits(c['fields']['after39'][:,-1].contiguous().cuda())
                            tech=tech and t.equal(logits,restored)
                            n=len(c['idx']);values={key:(val[:n].numpy() if key=='span_mean' else val[:n].view(t.uint16).numpy()) for key,val in c['fields'].items()}
                            fname=f'name-field-{j:03}.npz'
                            np.savez_compressed(D/fname,ids=[qs[i]['case_id'] for i in c['idx']],**values);files.append(fname)
                        for k,i in enumerate(c['idx']):
                            ti=tops[k];tokens[i].append(ti)
                            if ti in eos:ended.add(i)
                            if step==0:first[i]=dict(first_id=ti,first_text=m.tok.decode([ti]),scores=scores[k].cpu().tolist())
                    print(f'Generated step {step+1}; EOS {len(ended)}/{sample_count}; elapsed {time.monotonic()-start:.1f}s.',flush=True)
                out=[]
                for i,q in enumerate(qs):
                    text=m.tok.decode(tokens[i][:-1] if i in ended else tokens[i],skip_special_tokens=False)
                    word=text.strip().casefold();word='gray' if word=='grey' else word
                    out.append(dict(case_id=q['case_id'],family_id=q['family_id'],noun=q['noun'],frame=q['frame'],stage=q['stage'],
                        expected=q['expected'],category=q['category'],output=text,eos=i in ended,generated_ids=tokens[i],correct=i in ended and word==q['expected'],
                        word=word if i in ended else None,**first[i]))
                write_lines(D/'native-answers.jsonl',out)
                save(D/'native.json',dict(files={n:file_sha(D/n) for n in files},fields=FIELDS,exact=tech,cases=sample_count,weights=plan['acquisition']['model_snapshot'],
                     positions=['token before name','last name token','following period','end of prompt'],eos=sorted(eos),seconds=time.monotonic()-start))
                assert tech
            finally:m.close()
        print('Completed native capture; GPU lease released.',flush=True)
