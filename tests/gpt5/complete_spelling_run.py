"""Evaluate the original Qwen conditional on actual archived prefixes and five continuations."""
from contextlib import redirect_stdout
from functools import partial
import hashlib
import os
import sys
import time
from unittest.mock import patch
import numpy as np
from complete_spelling_history import D,SPELL,FINE,REQUEST,ROOT,read,save,file_sha,checked_dir
from unaided_colour_memory import lines,write_lines

def checksum(bits):
    return hashlib.sha256(bits.tobytes()).hexdigest()

def collect():
    if (D/'capture.json').is_file():
        cap=read(D/'capture.json');assert all(file_sha(D/k)==v for k,v in cap['files'].items())
        return
    tmp=checked_dir(D/'tmp',4*2**30,operation='完整拼写真实条件词表')
    for key in ('TEMP','TMP','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):os.environ[key]=str(tmp)
    sys.path.insert(0,str(ROOT/'tests/glm5'))
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from source_binding_resources import resources
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    qs=lines(D/'questions.jsonl');by={q['case_id']:q for q in qs}
    spec=read(D/'material.json');starts=spec['starts']
    source={r['case_id']:r for r in lines(SPELL/'case_results.jsonl')}
    with np.load(REQUEST/'answer-states.npz') as z:states=dict(zip(z['ids'].tolist(),z['bf16'],strict=True))
    reused={};ids_by_prefix={tuple(q['input_ids']):q['case_id'] for q in qs}
    old={r['case_id']:r for r in lines(FINE/'case_results.jsonl')}
    for n in read(FINE/'capture.json')['files']:
        with np.load(FINE/n) as z:
            for key,bits in zip(z['ids'].tolist(),z['bf16'],strict=True):
                name=ids_by_prefix.get(tuple(old[key]['input_ids']))
                if name:reused[name]=bits.copy()
    phase_start=time.monotonic();archives={};records={};sent=spec['sentinels'];size=len(qs)
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Original BF16; first-step calibration 0 /',size,'natural first piece anchors',len(read(D/'history.json')['natural_first_piece_matches']),flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                def project(mat):
                    logits=m.logits(t.from_numpy(np.stack(mat)).view(t.bfloat16).cuda())
                    return logits.contiguous().cpu().view(t.uint16).numpy().copy()
                def forward(jobs,packed,tag):
                    width=80;tri=t.ones(width,width,device='cuda',dtype=t.bool).tril();chunks=[]
                    for offset in range(0,len(jobs),8):
                        part=jobs[offset:offset+8];batch=part+[part[-1]]*(8-len(part))
                        ids=t.full((8,width),m.tok.pad_token_id,dtype=t.long,device='cuda')
                        valid=t.zeros_like(ids,dtype=t.bool);pos=t.zeros_like(ids)
                        for j,(key,a) in enumerate(batch):
                            orig=by[key]['input_ids'];p=starts if packed else [a]
                            n=len(orig)+len(p);ids[j,-n:]=t.tensor(orig+p,device='cuda');valid[j,-n:]=True
                            pos[j,-n:]=t.tensor(list(range(len(orig)))+[len(orig)]*len(p),device='cuda')
                        mask=valid[:,None,None,:]&tri
                        if packed:
                            mask=mask.clone()
                            mask[:,:,-5:,-5:]=t.eye(5,dtype=t.bool,device='cuda')
                        chunks.append(dict(part=part,mask=mask,pos=pos,x=m.decoder.embed_tokens(ids).cpu()))
                    started=time.monotonic()
                    for b in range(40):
                        with m.block(b) as layer:
                            for c in chunks:
                                x=c['x'].cuda();q,k,v=m.qkv(layer,x,m.rope(x,c['pos']))
                                z=m.attention(layer,q,k,v,c['mask']).reshape_as(x)
                                post=x+layer.self_attn.o_proj(z);y=post+layer.mlp(layer.post_attention_layernorm(post))
                                c['x']=(y[:,-6:] if b==39 and packed else y[:,-1:] if b==39 else y).contiguous().cpu()
                        if b%5==0 or b==39:
                            elapsed=time.monotonic()-started
                            print(tag,'layer',b+1,'/40',len(jobs),'rows elapsed',round(elapsed,1),'ETA',round(elapsed*(39-b)/(b+1),1),resources(),flush=True)
                            checked_dir(D,512*2**20,operation='条件词表空间检查')
                    out={}
                    for c in chunks:
                        arr=c['x'].view(t.uint16).numpy()
                        for j,(key,a) in enumerate(c['part']):
                            if packed:
                                out[key,None]=arr[j,0].copy()
                                for l,st in enumerate(starts):out[key,st]=arr[j,l+1].copy()
                            else:out[key,a]=arr[j,-1].copy()
                    return out
                first=dict(reused);missing=[k for k in by if k not in first]
                for off in range(0,len(missing),8):
                    batch=missing[off:off+8];fill=batch+[batch[-1]]*(8-len(batch))
                    bits=project([states[k] for k in fill]); first.update({k:bits[j] for j,k in enumerate(batch)})
                assert all(checksum(bits)==source[k]['vocab_sha'] for k,bits in first.items())
                print('Verified first-step vocabulary hashes',len(first),'/',size,'parent vocab reused',len(reused),flush=True)
                serial=forward([(k,a) for a in starts for k in sent],False,'sentinel regular')
                packed=forward([(k,None) for k in sent],True,'sentinel shared prefix')
                checks=[]
                for a in starts:
                    lhs=project([serial[k,a] for k in sent]);rhs=project([packed[k,a] for k in sent])
                    for j,k in enumerate(sent):
                        checks.append(dict(case=k,first=a,state_match=bool(np.array_equal(serial[k,a],packed[k,a])),
                            vocabulary_match=bool(np.array_equal(lhs[j],rhs[j])),baseline_match=bool(np.array_equal(packed[k,None],states[k]))))
                share=all(all(r[name] for name in ('state_match','vocabulary_match','baseline_match')) for r in checks)
                save(D/'sentinels.json',dict(rows=checks,shared_prefix=share))
                print('Sentinel selected',('shared-prefix' if share else 'original sequential layout'),flush=True)
                keys=[k for k in by if k not in sent];remaining=list(by)
                raw=serial
                if share:
                    computed=forward([(k,None) for k in keys],True,'main shared')
                    drift=[k for k in keys if not np.array_equal(computed[k,None],states[k])]
                    print('Packed prefix mismatches, recompute using regular layout',len(drift),flush=True)
                    for k in keys:
                        if k not in drift:
                            for a in starts:raw[k,a]=computed[k,a]
                    if drift:raw.update(forward([(k,a) for a in starts for k in drift],False,'conventional correction'))
                else:
                    drift=[];raw.update(forward([(k,a) for a in starts for k in keys],False,'main original'))
                anchors=[]
                for off in range(0,size,8):
                    batch=remaining[off:off+8];fill=batch+[batch[-1]]*(8-len(batch))
                    projected=np.stack([project([raw[k,a] for k in fill])[:len(batch)] for a in starts],axis=1)
                    native=np.stack([first[k] for k in batch]);name=f'word-vocab-{off//8:03}.npz'
                    np.savez_compressed(D/name,ids=batch,starts=starts,first=native,second=projected,
                         states=np.stack([[raw[k,a] for a in starts] for k in batch]))
                    archives[name]=file_sha(D/name)
                    for j,k in enumerate(batch):
                        records[k]=dict(file=name,row=j)
                        g=source[k]['generated_ids']
                        if g[0] in starts and len(g)>1:
                            z=(projected[j,starts.index(g[0])].astype('uint32')<<16).view('float32')
                            anchors.append(dict(case=k,first=g[0],recorded=g[1],actual=int(z.argmax()),equal=int(z.argmax())==g[1]))
                    if off%40==0 or off+8>=size:
                        print('Saved complete vocabulary rows',off+len(batch),'/',size,'elapsed',round(time.monotonic()-phase_start),resources(),flush=True)
                good=len(anchors)==len(read(D/'history.json')['natural_first_piece_matches']) and all(r['equal'] for r in anchors)
                save(D/'capture.json',dict(files=archives,index=records,native_reused=len(reused),native_projected=len(missing),
                    rows=size,forced=len(raw),packed=share,packed_fallback=drift,anchors=anchors,passed=good,seconds=time.monotonic()-phase_start))
                print('Conditional natural second-token checks',good,anchors,flush=True)
            finally:m.close()
