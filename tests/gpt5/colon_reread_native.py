"""Native all-layer rerouting only at the naturally generated colon query."""
from contextlib import redirect_stdout
from functools import partial
import os,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from colon_reread import D,PARENT,ROOT,ARMS,read,rows,save,write_rows,file_sha,checked_dir,digest
from b29_cache_native import chunks,bits
from b29_cache_review import bf16,logprob
from real_object_color_atlas import rotate
from neutral_colon_score import outcome,CATEGORIES

def matched_write(t,base,delta):
    origin=base.float();target=delta.norm(dim=-1);direction=rotate(delta);scale=t.ones_like(target)
    best=base.clone();err=target.clone()
    for _ in range(3):
        proposal=(origin+direction*scale[:,None]).to(base.dtype);norm=(proposal.float()-origin).norm(dim=-1)
        diff=(norm-target).abs();take=diff<err
        best=t.where(take[:,None],proposal,best);err=t.minimum(err,diff)
        scale*=t.where(norm>0,target/norm.clamp_min(1e-20),t.ones_like(norm))
    return best

def probabilities(t,q,k,m,mask):
    kk=k.repeat_interleave(m.groups,dim=1)
    logits=(q[:,:,-1,None,:].float()*kk.float()).sum(-1)*128**-.5
    return logits.masked_fill(~mask[:,None,:],-t.inf).softmax(-1)

def summaries(words,ref,tok,choices,punct,q):
    z=bf16(words);lp=logprob(z);p=np.exp(lp);i=int(z.argmax());a=float(z[i]);z[i]=-np.inf;j=int(z.argmax())
    group=np.array([np.logaddexp.reduce(lp[ix]) for ix in choices]);word=tok.decode([i])
    return dict(top=i,word=word,winner=a,runner=j,runner_word=tok.decode([j]),runner_logit=float(z[j]),tied=a==z[j].item(),
        margin=float(group[q['target']]-group[q['rival']]),colour_mass=np.exp(group).tolist(),punct_mass=float(p[punct].sum()),
        kl=max(0.,float(np.sum(np.exp(ref)*(ref-lp)))),actual_class=CATEGORIES[outcome(i,word,choices)])

def sweep(m,qq,label,choices,punct):
    from long_color_binding import progress
    t=m.t;packs=chunks(m,qq,True);tic=time.monotonic()
    for c in packs:
        c['ctx']=t.zeros_like(c['span'])
        for i,r in enumerate(c['qq']):
            offset=64-1-len(r['input_ids']);c['ctx'][i,[offset+j for j in r['context_span']]]=True
        c['mass']=[];c['ds']=[];c['fields']=[];c['pre']=[];c['err']=[]
        c['nounmask']=c['mask'].clone();c['ctxmask']=c['mask'].clone()
        c['nounmask'][:,0,-1]&=~c['span'];c['ctxmask'][:,0,-1]&=~c['ctx']
    for b in range(40):
        with m.block(b) as l:
            for c in packs:
                n=c['n'];states={};masses=None;ds={};errors=[];prefix=[];deltas={}
                for a in ARMS:
                    x=c['x'].get(a,c['x']['native']).cuda()
                    q,k,v=m.qkv(l,x,m.rope(x,c['pos']))
                    z=m.attention(l,q,k,v,c['mask']).reshape_as(x);post=x+l.self_attn.o_proj(z)
                    if a=='native':
                        w=probabilities(t,q,k,m,c['valid'])
                        masses=t.stack(((w*c['span'][:,None,:]).sum(-1),(w*c['ctx'][:,None,:]).sum(-1)),1)
                        errors.append((w.sum(-1)-1).abs().amax(1))
                    if a in ('noun','context','restore'):
                        mask=c['ctxmask'] if a=='context' else c['nounmask']
                        masked=m.attention(l,q,k,v,mask).reshape_as(x)
                        if a=='restore':
                            masked[:,-1]=z[:,-1]
                        else:
                            w=probabilities(t,q,k,m,mask[:,0,-1]);excluded=c['ctx'] if a=='context' else c['span']
                            errors.append(t.maximum((w.sum(-1)-1).abs().amax(1),(w*excluded[:,None,:]).sum(-1).amax(1)))
                        edited=x+l.self_attn.o_proj(masked)
                        delta=edited[:,-1].float()-post[:,-1].float()
                        if a=='noun':source=delta.clone();deltas[a]=delta[:n].cpu().numpy()
                        ds[a]=delta.norm(dim=-1)
                        post=edited
                    if a=='rotated':
                        local=matched_write(t,post[:,-1],source)
                        dx=local.float()-post[:,-1].float();ds[a]=dx.norm(dim=-1);deltas[a]=dx[:n].cpu().numpy()
                        post[:,-1]=local
                    y=post+l.mlp(l.post_attention_layernorm(post))
                    if a=='native':clean=y
                    else:
                        same=(y[:,:-1]==clean[:,:-1]).all(-1)
                        prefix.append((same|~c['valid'][:,:-1]).all(-1))
                    states[a]=y.cpu()
                c['x']=states
                c['mass'].append(masses[:n].cpu().numpy())
                c['ds'].append(t.stack([ds[a] for a in ('noun','rotated','context','restore')],1)[:n].cpu().numpy())
                c['pre'].append(t.stack(prefix).all(0)[:n].cpu().tolist());c['err'].append(t.stack(errors).amax(0)[:n].cpu().tolist())
                c['fields'].append(np.stack((deltas['noun'],deltas['rotated']),axis=1))
        if b in (0,9,19,29,39):progress(label+' colon source mask, rotation and restore',b+1,40,tic,m)
    result=[];files=[];cache={}
    for j,c in enumerate(packs):
        n=c['n'];group=c['qq'][:n];ids=[q['case_id'] for q in group]
        logits={a:bits(t,m.logits(c['x'][a][:,-1].cuda())[:n]) for a in ARMS};base=logits['native']
        fields=label+'-fields-'+str(j).zfill(3)+'.npz';vocab=label+'-vocab-'+str(j).zfill(3)+'.npz';files.extend([fields,vocab])
        mm=np.stack(c['mass'],1);dose=np.stack(c['ds'],1);field=np.stack(c['fields'],1)
        np.savez_compressed(D/fields,ids=ids,mass=mm,dose=dose,write=field,prefix=np.asarray(c['pre']).T,errors=np.asarray(c['err']).T)
        np.savez_compressed(D/vocab,ids=ids,native=base,**{a:np.bitwise_xor(base,logits[a]) for a in ARMS if a!='native'})
        for i,r in enumerate(group):
            prev=r['second_field'];name=prev['file']
            if name not in cache:
                with np.load(PARENT/name) as z:cache[name]=(z['ids'].tolist(),z['logits'].copy())
            ki,original=cache[name];assert ki[prev['row']]==r['case_id']
            d,rot,ctx,rest=dose[i].T.astype(float);den=np.linalg.norm(d)
            good=np.where(d>=.01,abs(rot-d)<=.1*d,abs(rot-d)<=.01)
            cr=np.linalg.norm(rot)/den if den else 0.
            flags=dict(first=r['first_verified'],parent=np.array_equal(base[i],original[prev['row']]),restore=np.array_equal(base[i],logits['restore'][i]) and not np.any(rest),
                prefix=bool(np.asarray(c['pre'])[:,i].all()),mask=float(np.max(np.asarray(c['err'])[:,i]))<=2e-5,dose=bool(good.all() and den>=.01 and .90<=cr<=1.10))
            lp=logprob(bf16(base[i]))
            metrics={a:summaries(logits[a][i],lp,m.tok,choices,punct,r) for a in ARMS}
            result.append(dict(r,checks=flags,eligible=all(flags.values()),metrics=metrics,doses=dose[i].tolist(),dose_ratio=float(cr),max_mask_error=float(np.max(np.asarray(c['err'])[:,i])),
                unmatched_layers=np.where(~good)[0].tolist(),source_mass=mm[i,:,0].mean(axis=1).tolist(),context_mass=mm[i,:,1].mean(axis=1).tolist(),
                sums=[float(v.sum()) for v in (d,rot,ctx)],l2=[float(np.linalg.norm(v)) for v in (d,rot,ctx)],fields=fields,vocab=vocab,row=i,missing=[]))
        del field
    write_rows(D/(label+'-cases.jsonl'),result)
    return result,files

def run():
    cfg=read(D/'protocol.json');assert digest(cfg)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert all(file_sha(Path(__file__).with_name(k))==v for k,v in cfg['analysis']['selection']['versions'].items())
    assert file_sha(D/'questions.jsonl')==cfg['dataset']['content_sha256']
    checked_dir(D,2*2**30,operation='冒号处屏蔽物名的原生实验')
    scratch=checked_dir(D/'tmp',100*2**20,operation='专用缓存')
    for k,n in [('TEMP',''),('TMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    from b29_within_layout import D as KC
    choices=read(PARENT/'capture.json')['choices'];punct=read(KC/'capture.json')['punctuation_ids']
    qq=rows(D/'questions.jsonl');pilot=set(read(D/'frame.json')['pilot']);tic=time.monotonic()
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Calibrating 4 discovery cases before',len(qq),'cases. CUDA BF16 12x64.',flush=True)
        checked_model_snapshot()
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            m=Engine()
            try:
                assert all(m.tok.encode(r['prompt'],add_special_tokens=False)==r['input_ids'] and r['first']==25 for r in qq)
                pr,files=sweep(m,[r for r in qq if r['case_id'] in pilot],'pilot',choices,punct)
                ok=all(r['eligible'] for r in pr);save(D/'pilot.json',dict(passed=ok,checks={r['case_id']:r['checks'] for r in pr},files=files))
                print('Pilot',sum(r['eligible'] for r in pr),'of',len(pr),flush=True)
                active=pr
                if ok:
                    checked_dir(D,1700*2**20,operation='留出测量及全词表')
                    active,f=sweep(m,qq,'main',choices,punct);files=files+f
                idx={r['case_id']:r for r in active}
                write_rows(D/'case_results.jsonl',[idx.get(q['case_id'],dict(q,eligible=False,checks={},metrics=None,missing=['发现试跑未过门，按冻结规则停采'])) for q in qq])
                save(D/'capture.json',dict(run=read(D/'registration.json')['id'],pilot_pass=ok,files=files,n=len(active),choices=choices,seconds=time.monotonic()-tic,
                    order=dict(mass=['noun','context'],write=['noun','rotated'],dose=['noun','rotated','context','restore']),raw='write: native BF16 post-attention values subtracted in float32; logits: raw BF16 words, XOR against native; source mass: native FP32 softmax'))
                print('Measured',len(active),'eligible',sum(r['eligible'] for r in active),flush=True)
            finally:m.close()
