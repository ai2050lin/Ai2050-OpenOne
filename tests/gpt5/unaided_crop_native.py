"""Native greedy free generation with a common physical prefix start."""
from functools import partial
from unittest.mock import patch
import time
import numpy as np
from unaided_crop_flesh import checked_dir,lines,save,write_lines,file_sha,PARTS


def collect(w,plan):
    import torch as t
    from unaided_colour_run import checked_model_snapshot,progress
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    checked_dir(w,4*2**30,operation='原生薯类品种逐题采集')
    qs=lines(w/'questions.jsonl');gen=plan['acquisition']['generation']
    batch,width,cap=gen['batch'],gen['width'],gen['max_new_tokens']
    print('Validating Qwen BF16 snapshot;',len(qs),'frozen original inputs',flush=True);checked_model_snapshot()
    start=time.monotonic();ids_out=[[] for q in qs];ended=set();files={};first={}
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
        m=Engine()
        try:
            eos=m.model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
            b=t.arange(batch,device='cuda');positions=t.arange(width,device='cuda');tri=positions[None,:]<=positions[:,None]
            for step in range(cap):
                active=[i for i in range(len(qs)) if i not in ended]
                if not active:break
                chunks=[];began=time.monotonic()
                for offset in range(0,len(active),batch):
                    idx=active[offset:offset+batch];filled=idx+[idx[-1]]*(batch-len(idx));ids=t.full((batch,width),m.tok.pad_token_id,device='cuda')
                    ends=[];sites=[]
                    for j,i in enumerate(filled):
                        seq=qs[i]['input_ids']+ids_out[i];assert len(seq)<=width
                        ids[j,:len(seq)]=t.tensor(seq,device='cuda');ends.append(len(seq)-1);sites.append(qs[i]['sites'])
                    end=t.tensor(ends,device='cuda');ix=t.tensor(sites,device='cuda');valid=positions<=end[:,None]
                    pos=positions.expand(batch,-1).masked_fill(~valid,0);mask=valid[:,None,None,:]&tri
                    assert t.equal(mask[b,0,end],valid)
                    x=m.decoder.embed_tokens(ids)
                    fields={'embed':x[b[:,None],ix].cpu()} if step==0 else {}
                    chunks.append(dict(idx=idx,end=end,sites=ix,x=x.cpu(),pos=pos,mask=mask,fields=fields))
                for bi in range(40):
                    with m.block(bi) as layer:
                        for c in chunks:
                            x=c['x'].cuda();q,k,v=m.qkv(layer,x,m.rope(x,c['pos']))
                            z=m.attention(layer,q,k,v,c['mask']).reshape_as(x)
                            post=x+layer.self_attn.o_proj(z);write=layer.mlp(layer.post_attention_layernorm(post));y=post+write
                            ix=c['sites']
                            if step==0 and bi==20:
                                c['fields'].update(before20=post[b[:,None],ix].cpu(),write20=write[b[:,None],ix].cpu(),after20=y[b[:,None],ix].cpu())
                            if step==0 and bi==39:c['fields']['after39']=y[b[:,None],ix].cpu()
                            c['x']=y.cpu() if bi<39 else y[b,c['end']].contiguous().cpu()
                    if bi in (0,19,39):progress(f'crop generation {step+1}/{cap}',bi+1,40,began,m)
                for c in chunks:
                    logits=m.logits(c['x'].cuda());tops=logits.argmax(-1).tolist();n=len(c['idx'])
                    if step==0:
                        restored=m.logits(c['fields']['after39'][:,-1].contiguous().cuda());assert t.equal(restored,logits)
                        fields={k:tensor[:n].contiguous().view(t.uint16).numpy() for k,tensor in c['fields'].items()}
                        fname=f'crop-field-{len(files):02}.npz'
                        np.savez_compressed(w/fname,ids=[qs[i]['case_id'] for i in c['idx']],logits=logits[:n].cpu().view(t.uint16).numpy(),**fields)
                        files[fname]=file_sha(w/fname)
                    for j,i in enumerate(c['idx']):
                        token=tops[j];ids_out[i].append(token)
                        if token in eos:ended.add(i)
                        if step==0:first[i]=m.tok.decode([token],skip_special_tokens=False)
                write_lines(w/'generation-checkpoint.jsonl',[dict(case_id=q['case_id'],ids=ids_out[i],eos=i in ended) for i,q in enumerate(qs)])
                print(f'Generated {step+1}/{cap} steps; ended {len(ended)}/{len(qs)}; elapsed {time.monotonic()-start:.1f}s',flush=True)
            records=[]
            for i,q in enumerate(qs):
                ids=ids_out[i];e=i in ended
                records.append(dict(case_id=q['case_id'],generated_ids=ids,eos=e,output=m.tok.decode(ids[:-1] if e else ids,skip_special_tokens=False),first_text=first[i]))
            write_lines(w/'native-answers.jsonl',records)
            save(w/'native.json',dict(files=files,eos=sorted(eos),positions=PARTS,start=0,width=width,weights=plan['acquisition']['model_snapshot'],seconds=time.monotonic()-start))
        finally:m.close()
