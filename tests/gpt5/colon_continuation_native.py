"""Continue native and source-rerouted colon histories with their own real K/V caches."""
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch
import os,time
import numpy as np
from colon_continuation import D,PARENT,ARMS,LIMIT,read,rows,write_rows,save,digest,file_sha,checked_dir
from colon_reread_native import matched_write,chunks,bits,bf16
from colon_continuation_score import classify

def record(m,scores):
    t=m.t;first=scores.argmax(-1);top=scores.gather(1,first[:,None]).flatten()
    rest=scores.clone();rest.scatter_(1,first[:,None],-t.inf);second=rest.argmax(-1);runner=rest.gather(1,second[:,None]).flatten()
    return [[int(i),float(v),int(j),float(w)] for i,v,j,w in zip(first.tolist(),top.tolist(),second.tolist(),runner.tolist())]

def parent_fields(qq):
    saved={};by={}
    for r in qq:
        ref=r['parent_index'];name=ref['fields']
        if name not in saved:
            with np.load(PARENT/name) as z:saved[name]=(z['ids'].tolist(),z['write'].copy(),z['dose'].copy())
        ids,w,ds=saved[name];j=ref['row'];assert ids[j]==r['case_id'];by[r['case_id']]=(w[j],ds[j])
    return by

def prefill(m,qq,label,pilot,prior):
    from long_color_binding import progress
    t=m.t;packs=chunks(m,qq,True);refs=parent_fields(qq);tic=time.monotonic()
    for c in packs:
        c.update(common=[],col={a:[] for a in ARMS},hist={a:{} for a in ARMS},trajectory={a:[[] for _ in range(c['n'])] for a in ARMS},oracle={},whole={},checks={k:np.ones(c['n'],bool) for k in ('prefix','restore','dose','second','visible')})
        c['lookup']=dict(zip([q['case_id'] for q in c['qq']],c['qq']))
        c['stopmask']=c['mask'].clone();c['stopmask'][:,0,-1]&=~c['span']
        if pilot:
            for a in ARMS:
                word=t.tensor([prior[r['case_id']]['metrics'][a]['top'] for r in c['qq']],device='cuda')[:,None]
                c['oracle'][a]=m.decoder.embed_tokens(word).cpu()
    for b in range(40):
        with m.block(b) as l:
            for c in packs:
                n=c['n'];out={}
                for a in (*ARMS,'restore'):
                    x=c['x'].get(a,c['x']['native']).cuda();q,k,v=m.qkv(l,x,m.rope(x,c['pos']))
                    z=m.attention(l,q,k,v,c['mask']).reshape_as(x);post=x+l.self_attn.o_proj(z)
                    if a=='native':
                        clean_k=k;clean_v=v
                        c['common'].append((k[:,:,:-1].contiguous().cpu(),v[:,:,:-1].contiguous().cpu()))
                    else:
                        eq=(k[:,:,:-1]==clean_k[:,:,:-1]) & (v[:,:,:-1]==clean_v[:,:,:-1])
                        c['checks']['prefix']&=eq[:n].reshape(n,-1).all(1).cpu().numpy()
                    if a=='restore':
                        same=(k==clean_k)&(v==clean_v);c['checks']['restore']&=same[:n].reshape(n,-1).all(1).cpu().numpy()
                    else:c['col'][a].append((k[:,:,-1:].contiguous().cpu(),v[:,:,-1:].contiguous().cpu()))
                    if a in ('noun','restore'):
                        masked=m.attention(l,q,k,v,c['stopmask']).reshape_as(x)
                        if a=='restore':masked[:,-1]=z[:,-1]
                        edited=x+l.self_attn.o_proj(masked)
                        if a=='noun':source=edited[:,-1].float()-post[:,-1].float()
                        post=edited
                    if a=='rotated':
                        applied=matched_write(t,post[:,-1],source);rot=applied.float()-post[:,-1].float()
                        post[:,-1]=applied
                        raw=t.stack((source,rot),1)[:n].cpu().numpy();dose=t.stack((source.norm(dim=-1),rot.norm(dim=-1)),1)[:n].cpu().numpy()
                        for i,r in enumerate(c['qq'][:n]):
                            w,ds=refs[r['case_id']];c['checks']['dose'][i]&=np.array_equal(raw[i],w[b]) and np.array_equal(dose[i],ds[b,:2])
                    y=post+l.mlp(l.post_attention_layernorm(post))
                    if a=='native':clean=y
                    else:
                        c['checks']['visible']&=(y[:n,:-1]==clean[:n,:-1]).reshape(n,-1).all(1).cpu().numpy()
                        if a=='restore':c['checks']['restore']&=(y[:n]==clean[:n]).reshape(n,-1).all(1).cpu().numpy()
                    out[a]=y.cpu()
                    if pilot and a in ARMS:
                        # Independent third-position reference uses live complete K/V, before packing or any cache readback.
                        h=c['oracle'][a].cuda();pos=c['pos'][:,-1:]+1
                        q1,k1,v1=m.qkv(l,h,m.rope(h,pos))
                        kk=t.cat((k,k1),2);vv=t.cat((v,v1),2)
                        vis=t.cat((c['valid'],t.ones_like(c['valid'][:,:1])),1)[:,None,None,:]
                        att=m.attention(l,q1,kk,vv,vis);c['oracle'][a]=m.residual(l,h,att).cpu()
                c['x']=out
        if b in (0,9,19,29,39):progress(label+' per-arm prefix KV',b+1,40,tic,m)
    files=[];known={}
    for pack,c in enumerate(packs):
        n=c['n'];group=c['qq'][:n];ids=[r['case_id'] for r in group]
        for a in (*ARMS,'restore'):c['whole'][a]=bits(t,m.logits(c['x'][a][:,-1].cuda())[:n])
        for i,r in enumerate(group):
            ref=r['parent_index'];name=ref['vocab']
            if name not in known:
                with np.load(PARENT/name) as z:known[name]={k:z[k] for k in ('ids','native','noun','rotated','restore')}
            z=known[name];j=ref['row'];assert z['ids'][j]==r['case_id']
            for a in (*ARMS,'restore'):
                ref=z['native'][j] if a=='native' else z[a][j]^z['native'][j]
                c['checks']['second'][i]&=np.array_equal(c['whole'][a][i],ref)
        for a in ARMS:
            c['next_'+a]=m.logits(c['x'][a][:,-1].cuda()).argmax(-1)
            qscores=record(m,m.logits(c['x'][a][:,-1].cuda()))
            for i,r in enumerate(group):c['trajectory'][a][i].append(qscores[i])
        c['checks']['restore']&=np.all(c['whole']['native']==c['whole']['restore'],axis=1)
        if pilot:c['oracle']={a:bits(t,m.logits(c['oracle'][a][:,-1].cuda())[:n]) for a in ARMS}
        name=f'{label}-colon-kv-{pack:03d}.npz';files.append(name)
        kv=np.stack([np.stack([np.stack([bits(t,x[:n,:,0,:]) for x in pair],1) for pair in c['col'][a]],1) for a in ARMS],2)
        np.savez_compressed(D/name,ids=ids,kv=kv)
        c['kv_file']=name;c.pop('whole');c.pop('x')
    return packs,files

def take_steps(m,packs,label,limit,pilot):
    from long_color_binding import progress
    t=m.t;tic=time.monotonic();e=m.model.generation_config.eos_token_id;eos={e} if isinstance(e,int) else set(e)
    files=[];third_ok=True
    for step in range(1,limit):
        checked_dir(D,256*2**20,operation='逐词自然续写')
        for c in packs:
            c['hidden']={a:m.decoder.embed_tokens(c['next_'+a][:,None]).cpu() for a in ARMS}
            c['mask1']=t.cat((c['valid'],t.ones((12,step),dtype=t.bool,device='cuda')),1)[:,None,None,:]
        for b in range(40):
            with m.block(b) as l:
                for c in packs:
                    pk,pv=[x.cuda() for x in c['common'][b]]
                    for a in ARMS:
                        h=c['hidden'][a].cuda();pos=c['pos'][:,-1:]+step
                        q,k,v=m.qkv(l,h,m.rope(h,pos));ck,cv=[x.cuda() for x in c['col'][a][b]]
                        if b not in c['hist'][a]:
                            shape=(12,8,limit-1,128)
                            c['hist'][a][b]=tuple(t.empty(shape,dtype=t.bfloat16) for _ in range(2))
                        hk,hv=c['hist'][a][b];hk[:,:,step-1:step]=k.cpu();hv[:,:,step-1:step]=v.cpu()
                        keys=t.cat((pk,ck,hk[:,:,:step].cuda()),2);vals=t.cat((pv,cv,hv[:,:,:step].cuda()),2)
                        z=m.attention(l,q,keys,vals,c['mask1']);c['hidden'][a]=m.residual(l,h,z).cpu()
        active=False
        for ci,c in enumerate(packs):
            audits={}
            for a in ARMS:
                logits=m.logits(c['hidden'][a][:,-1].cuda());chosen=record(m,logits)
                c['next_'+a]=logits.argmax(-1)
                if pilot and step==1:
                    word=bits(t,logits[:c['n']]);audits[a]=word;audits['live_'+a]=c['oracle'][a];third_ok&=np.array_equal(word,c['oracle'][a])
                for i,tr in enumerate(c['trajectory'][a]):
                    if not all(v[i] for v in c['checks'].values()):continue
                    if tr[-1][0] not in eos:tr.append(chosen[i])
                    if tr[-1][0] not in eos:active=True
            if audits:
                fn=f'{label}-third-vocab-{ci:03d}.npz';np.savez_compressed(D/fn,**audits);files.append(fn)
        progress(label+' real cached greedy step',step+1,limit,tic,m)
        if step==1 and not third_ok:break
        if step%5==0 or step+1==limit:
            checkpoint=[dict(case_id=r['case_id'],tokens={a:c['trajectory'][a][i] for a in ARMS}) for c in packs for i,r in enumerate(c['qq'][:c['n']])]
            write_rows(D/(label+'-checkpoint.jsonl'),checkpoint)
        if not active:break
    out=[]
    for c in packs:
        for i,r in enumerate(c['qq'][:c['n']]):
            arms={}
            for a in ARMS:
                tr=c['trajectory'][a][i];idx=[v[0] for v in tr];ended=idx[-1] in eos
                text=m.tok.decode(idx[:-1] if ended else idx,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                full=m.tok.decode(idx,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                result=classify(text,ended,r['noun'])
                when=None
                if result['offset'] is not None:
                    # Character offset in full decode, with full-word token boundary.
                    pos=result['offset'];finish=pos+len(next(x for x in ('grey','gray',result['colour']) if text[pos:].lower().startswith(x) and (x==result['colour'] or result['colour']=='gray')))
                    when=next(ti for ti in range(1,len(idx)+1) if m.tok.decode(idx[:ti],clean_up_tokenization_spaces=False).startswith(text[:finish]))
                arms[a]=dict(trace=tr,ids=idx,pieces=[m.tok.decode([j],clean_up_tokenization_spaces=False) for j in idx],raw=full,text=text,eos=ended,stop='EOS' if ended else ('budget' if len(idx)==limit else 'calibration'),score=result,first_colour_step=when)
            checks={k:bool(v[i]) for k,v in c['checks'].items()};checks['third']=bool(third_ok) if pilot else True
            out.append(dict(r,arms=arms,eligible=all(checks.values()),checks=checks,kv_file=c['kv_file'],row=i,missing=[]))
    return out,files,third_ok

def run():
    plan=read(D/'protocol.json');assert digest(plan)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert file_sha(D/'questions.jsonl')==plan['dataset']['content_sha256'] and all(file_sha(Path(__file__).with_name(k))==v for k,v in plan['analysis']['selection']['versions'].items())
    checked_dir(D,3*2**30,operation='三条原生缓存续文');scratch=checked_dir(D/'tmp',64*2**20,operation='专用缓存')
    for k,n in [('TEMP',''),('TMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    qq=rows(D/'questions.jsonl');pilot=set(read(D/'frame.json')['pilot']);prior={r['case_id']:r for r in rows(PARENT/'case_results.jsonl')}
    tic=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Starting 4 discovery cases. Joint denominator',len(qq),'40 tokens after colon.',flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                assert all(m.tok.encode(r['prompt'],add_special_tokens=False)==r['input_ids'] and r['first']==25 for r in qq)
                packs,files=prefill(m,[r for r in qq if r['case_id'] in pilot],'pilot',True,prior)
                pref_ok=all(v.all() for c in packs for v in c['checks'].values())
                active,extra,third=take_steps(m,packs,'pilot',4 if pref_ok else 1,True);files+=extra;ok=pref_ok and third
                write_rows(D/'pilot-cases.jsonl',active);save(D/'pilot.json',dict(passed=bool(ok),prefix=bool(pref_ok),third=bool(third) if pref_ok else None,checks=[r['checks'] for r in active]))
                print('Pilot finished',ok,'elapsed',time.monotonic()-tic,flush=True);del packs
                if ok:
                    pr={r['case_id']:r for r in active}
                    packs,extra=prefill(m,qq,'main',False,prior);files+=extra
                    # Prefix-mismatched rows may not contribute to inference.
                    active,extra,_=take_steps(m,packs,'main',LIMIT,False);files+=extra
                    for r in active:
                        if r['case_id'] in pr:
                            s=pr[r['case_id']]
                            r['checks']['pilot_repeat']=all(r['arms'][a]['trace'][:len(s['arms'][a]['trace'])]==s['arms'][a]['trace'] for a in ARMS)
                            r['eligible']&=r['checks']['pilot_repeat']
                    del packs
                idx={r['case_id']:r for r in active};write_rows(D/'case_results.jsonl',[idx.get(q['case_id'],dict(q,eligible=False,arms=None,missing=['试跑未过门，留出未采集'])) for q in qq])
                save(D/'capture.json',dict(run=read(D/'registration.json')['id'],pilot_pass=bool(ok),measured=len(active),files=files,seconds=time.monotonic()-tic,limit=LIMIT))
                print('Completed',len(active),'eligible',sum(r['eligible'] for r in active),flush=True)
            finally:m.close()
