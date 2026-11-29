"""Two BF16 full-prefix passes and a separately assembled K/V-only route."""
from contextlib import redirect_stdout
from functools import partial
import os
import time
from unittest.mock import patch
import numpy as np
from b29_colour_cache import D,SRC,ROOT,KINDS,MODES,read,rows,write_rows,save,checked_dir,file_sha,digest
from b29_cache_metrics import punctuation_ids,measure,metrics

def chunks(m,questions,second):
    t=m.t;all_chunks=[]
    for j in range(0,len(questions),12):
        rr=questions[j:j+12];n=len(rr);qq=rr+[rr[-1]]*(12-n)
        ids=t.full((12,64),m.tok.pad_token_id,dtype=t.long,device='cuda')
        valid=t.zeros_like(ids,dtype=t.bool);span=t.zeros_like(valid)
        for i,q in enumerate(qq):
            seq=q['input_ids']+([q['first']] if second else [])
            off=64-len(seq);assert off>=0;ids[i,off:]=t.tensor(seq,device='cuda')
            valid[i,off:]=True;span[i,[off+k for k in q['span']]]=True
        mask=valid[:,None,None,:]&t.ones(64,64,dtype=t.bool,device='cuda').tril()
        all_chunks.append(dict(qq=qq,n=n,start=j,x={'native':m.decoder.embed_tokens(ids).cpu()},span=span,valid=valid,mask=mask,
            pos=(valid.cumsum(-1)-1).masked_fill(~valid,0),outside_equal=t.ones(12,dtype=t.bool,device='cuda'),kv_layout=t.ones((12,3),dtype=t.bool,device='cuda')))
    return all_chunks

def post(m,l,x,z):
    p=x+l.self_attn.o_proj(z)
    return p

def finish(l,p):
    return p+l.mlp(l.post_attention_layernorm(p))

def projected(m,l,c,x,query,k,v,z,at):
    t=m.t;sl=slice(14*128,15*128);g=14//m.groups
    allowed=c['mask'][:,0,at]&~c['span']
    old=z[:,at,sl].clone();query=query[:,:,at:at+1] if at!=-1 else query[:,:,-1:]
    masked=t.nn.functional.scaled_dot_product_attention(query[:,14:15],k[:,g:g+1],v[:,g:g+1],attn_mask=allowed[:,None,None,:],dropout_p=0.)[:,0,0]
    native=post(m,l,x,z);zm=z.clone();zm[:,at,sl]=masked
    edited=post(m,l,x,zm);delta=edited[:,at].float()-native[:,at].float()
    from real_object_color_atlas import rotate
    rot=native.clone();rot[:,at]=(native[:,at].float()+rotate(delta)).to(x.dtype)
    zm[:,at,sl]=old;rest=post(m,l,x,zm)
    dose=t.stack([delta.norm(dim=-1),(rot[:,at].float()-native[:,at].float()).norm(dim=-1)],-1)
    return dict(native=native,head=edited,rotate=rot,physical=rest),dose,old,masked

def bits(t,x):
    return x.contiguous().view(t.uint16).cpu().numpy()

def first_pass(m,questions,choices,caches):
    from real_object_color_atlas import logits_info
    from long_color_binding import progress
    t=m.t;packs=chunks(m,questions,False);start=time.monotonic();out={}
    for bi in range(40):
        with m.block(bi) as l:
            for c in packs:
                n,j=c['n'],c['start'];states={}
                for arm in KINDS if bi>=30 else ['native']:
                    x=c['x'][arm].cuda();q,k,v=m.qkv(l,x,m.rope(x,c['pos']))
                    if bi>=30:
                        if arm=='native':native_kv=(k,v)
                        if arm!='native':
                            for actual,clean in zip((k,v),native_kv):
                                same=(actual[:,:,:-1]==clean[:,:,:-1]).all(-1).all(1)
                                c['outside_equal']&=(same|~c['valid'][:,:-1]).all(1)
                                if arm=='physical':c['outside_equal']&=(actual[:,:,-1]==clean[:,:,-1]).all(-1).all(1)
                        if arm!='physical':
                            a=KINDS.index(arm)
                            for f,kv in enumerate((k,v)):caches[j:j+n,bi-30,a,f]=bits(t,kv[:n,:,-1])
                    z=m.attention(l,q,k,v,c['mask']).reshape_as(x)
                    if bi==29:
                        pp,c['dose'],old,edit=projected(m,l,c,x,q,k,v,z,-1)
                        c['head128']=t.stack((old,edit),1).float().cpu().numpy()
                        for a,p in pp.items():states[a]=finish(l,p).cpu()
                    else:states[arm]=finish(l,post(m,l,x,z)).cpu()
                c['x']=states
        if bi in (0,9,19,29,34,39):progress('first step: four source interventions',bi+1,40,start,m)
    head_data=[]
    for c in packs:
        z={a:m.logits(x[:,-1].cuda()) for a,x in c['x'].items()}
        top={a:v.argmax(-1).tolist() for a,v in z.items()}
        sc={a:logits_info(v,choices).cpu().numpy() for a,v in z.items()}
        for i,r in enumerate(c['qq'][:c['n']]):
            doses=c['dose'][i].tolist();err=max(abs(np.asarray(r['archived'][a]['scores'])-sc[a][i]).max() for a in KINDS)
            derr=max(abs(x-y) for x,y in zip(doses,r['doses']))
            same=all(top[a][i]==r['first'] for a in KINDS)
            restore=bool(t.equal(z['native'][i],z['physical'][i]));outside=bool(c['outside_equal'][i])
            out[r['case_id']]=dict(doses=doses,score_error=float(err),dose_error=derr,top={a:top[a][i] for a in KINDS},scores={a:sc[a][i].tolist() for a in KINDS},same_first=same,physical_reset=restore,outside_equal=outside,
                ok=bool(err<=1e-5 and derr<=1e-4 and doses[0]>=.01 and .9<=doses[1]/doses[0]<=1.1 and same and restore and outside))
        head_data.extend(c['head128'][:c['n']])
    np.savez_compressed(D/'prompt-cache.npz',ids=[r['case_id'] for r in questions],layers=np.arange(30,40),arms=['native','head','rotate'],fields=['K_after_RoPE','V'],kv=caches,head128=np.asarray(head_data))
    save(D/'first-step.json',out)
    return out

def second_pass(m,questions,checks,choices,caches,ptoken):
    from long_color_binding import progress
    t=m.t;pack=chunks(m,questions,True);tic=time.monotonic();records=[];outputs=[]
    for bi in range(40):
        with m.block(bi) as l:
            for c in pack:
                n,j=c['n'],c['start'];states={}
                if bi>=30:
                    idx=list(range(j,j+n))+[j+n-1]*(12-n)
                    donor=t.from_numpy(caches[idx,bi-30].copy()).view(t.bfloat16).cuda()
                for arm in MODES if bi>=30 else ['native']:
                    cache_only=arm not in ('native','head_full','rotate_full')
                    x=c['x'].get(arm,c['x']['native']).cuda()
                    if cache_only and x.shape[1]==1:
                        # Only the receiver's generated-token trajectory belongs to this KV branch.
                        base=c['x']['native'].cuda().clone();base[:,-1]=x[:,0];x=base
                    q,k,v=m.qkv(l,x,m.rope(x,c['pos']))
                    if bi>=30:
                        if arm in ('native','head_full','rotate_full'):
                            ai={'native':0,'head_full':1,'rotate_full':2}[arm]
                            for f,kv in enumerate((k,v)):
                                equal=(kv[:,:,-2]==donor[:,ai,f]).all(-1).all(1)
                                c['kv_layout'][:,ai]&=equal
                        else:
                            for f,kv in enumerate((k,v)):
                                clean=kv[:,:,-2].clone()
                                if arm=='noop':kv[:,:,-2]=clean
                                else:
                                    ai={'head_cache':1,'rotate_cache':2,'restored':1,'native_cache':0}[arm]
                                    kv[:,:,-2]=donor[:,ai,f]
                                    if arm=='restored':kv[:,:,-2]=donor[:,0,f]
                    z=m.attention(l,q,k,v,c['mask']).reshape_as(x)
                    if bi==29:
                        pp,_,_,_=projected(m,l,c,x,q,k,v,z,-2)
                        for name in ('native','head','rotate'):
                            states['native' if name=='native' else name+'_full']=finish(l,pp[name]).cpu()
                    else:
                        y=finish(l,post(m,l,x,z))
                        states[arm]=(y[:,-1:].contiguous() if cache_only else y).cpu()
                c['x']=states
        if bi in (0,9,19,29,34,39):progress('second step: direct, cache-only and recovery',bi+1,40,tic,m)
    refs={int(q['first']) for q in questions}; vocab={}
    for c in pack:
        n,j=c['n'],c['start'];zz={arm:m.logits(x[:,-1].cuda()) for arm,x in c['x'].items()}
        base=measure(zz['native'],choices,ptoken)
        stats={a:metrics(base,measure(z,choices,ptoken)) for a,z in zz.items()}
        native_bits=bits(t,zz['native'][:n])
        rawfile=f'vocab-{j:03}.npz'
        arrays={'ids':np.array([q['case_id'] for q in c['qq'][:n]]),'native':native_bits}
        for a,z in zz.items():
            if a!='native':arrays[a]=np.bitwise_xor(native_bits,bits(t,z[:n]))
        np.savez_compressed(D/rawfile,**arrays);outputs.append(rawfile)
        for i,r in enumerate(c['qq'][:n]):
            values={k:v[i] for k,v in stats.items()}
            for obj in values.values():refs.update([obj['top'],obj['runner']])
            normal=values['native'];prior=r['second']
            flags=dict(first=checks[r['case_id']]['ok'],parent_second=prior==[normal['top'],normal['winner'],normal['runner'],normal['runner_logit']],
                sham=not values['noop']['changed_logits'],physical=not values['restored']['changed_logits'],native_donor=not values['native_cache']['changed_logits'],
                head_reproduced=bool(t.equal(zz['head_full'][i],zz['head_cache'][i])),rotate_reproduced=bool(t.equal(zz['rotate_full'][i],zz['rotate_cache'][i])))
            records.append({k:r[k] for k in ('case_id','sense','noun','frame','expected','panel','prompt','input_ids','span','first','second')}|dict(first_check=checks[r['case_id']],checks=flags,eligible=all(flags.values()),
                hidden_layout_equal=c['kv_layout'][i].tolist(),metrics=values,source_file=rawfile,source_row=i,cache_row=j+i))
    vocab={str(k):m.tok.decode([k],skip_special_tokens=False) for k in sorted(refs)}
    save(D/'tokens.json',vocab);write_rows(D/'case_results.jsonl',records)
    return outputs

def collect():
    cfg=read(D/'protocol.json');assert digest(cfg)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert all(file_sha(ROOT/f)==h for f,h in cfg['analysis']['selection']['versions'].items())
    assert file_sha(D/'questions.jsonl')==cfg['dataset']['content_sha256']
    checked_dir(D,1536*2**20,operation='B29 同首词的 2 步缓存干预')
    scratch=checked_dir(D/'tmp',100*2**20,operation='专用临时目录')
    for k,n in [('TEMP',''),('TMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    qq=rows(D/'questions.jsonl');choices=read(SRC/'protocol.json')['analysis']['selection']['choices'];tic=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Checking parent snapshot. 0/78; CUDA BF16; fixed 12 x 64; two sweeps.',flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                assert all(m.tok.encode(q['prompt'],add_special_tokens=False)==q['input_ids'] for q in qq)
                caches=np.empty((len(qq),10,3,2,m.heads//m.groups,128),dtype=np.uint16)
                first=first_pass(m,qq,choices,caches)
                print('First-step calibration',sum(v['ok'] for v in first.values()),'/',len(qq),flush=True)
                if not all(v['ok'] for v in first.values()):
                    # The intact rows can still be reported. Do not acquire second-step data for failed rows.
                    indices=[i for i,r in enumerate(qq) if first[r['case_id']]['ok']]
                    qq=[qq[i] for i in indices];cache_index={q['case_id']:i for i,q in enumerate(rows(D/'questions.jsonl'))}
                    caches=caches[indices]
                else:cache_index={q['case_id']:i for i,q in enumerate(qq)}
                checked_dir(D,400*2**20,operation='完整词表读回文件')
                pt=punctuation_ids(m.tok,m.model.config.vocab_size)
                outputs=second_pass(m,qq,first,choices,caches,pt) if qq else []
                if not qq:write_rows(D/'case_results.jsonl',[]);save(D/'tokens.json',{})
                final=rows(D/'case_results.jsonl')
                for r in final:r['cache_row']=cache_index[r['case_id']]
                write_rows(D/'case_results.jsonl',final)
                save(D/'capture.json',dict(run=read(D/'registration.json')['id'],files=outputs,precision='native BF16 bit patterns, uint16; every other vocabulary stored XOR native',snapshot=cfg['acquisition']['model_snapshot'],punctuation_ids=pt,seconds=time.monotonic()-tic))
                print('Completed',len(final),'rows;',sum(r['eligible'] for r in final),'matched second-step comparisons.',flush=True)
            finally:m.close()
