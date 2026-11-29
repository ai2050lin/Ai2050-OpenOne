"""Same objects, same frozen B39 units, answer the colour either as a word or a counterbalanced letter."""
from collections import Counter
from functools import partial
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as B
import real_object_color_native as N
from real_object_color_material import COLORS,FRAMES,write_lines
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save,runtime_identity
from long_color_binding import checked_model_snapshot,progress

ENTRY=ROOT/'tests/gpt5/real_object_color_codes.py'
SRC=ROOT/'tests/gpt5/result/routine-work/run-7tfvu44i'
OUT=B.OUT/'word-or-code'
FORM=['Use the following color key: {key}. Think of the ordinary appearance of this object: {noun}. Report its usual color using only the key. The correct letter is',
      'Color coding sheet. {key}. For the following object, enter the code for its usual color in daylight. Object: {noun}. Its color code is']
KEYS=['green = A, gray = B','green = B, gray = A']
ARMS=['native','suppress','rotate','decoy','physical']
RULES=dict(sample='Retain the 39 earlier green/gray photo senses for paired cross-report transfer. Independently add all new unambiguous photo-sense names with 8..24 images and modal fraction >=.60 for green or gray, never previously in either complete survey name list. Keep cohorts and colours separate. Public objects; pretraining exposure unknown.',
    endpoint='Same question object, fixed two direct naming prompts or two letter-report prompts with the entire codebook green=A/gray=B or swapped, keeping the colour order fixed. Whole-vocabulary first token accepted only for the true upper-case letter, two mapped responses must BOTH be right on >=60% of objects in each code frame, each mapping >=70%, and natural naming >=50% per frame. >=12 objects per cohort and colour. If any cell fails, no edits for that cohort and colour. All rows including wrong responses kept.',
    test='At last token B39 only, compare the previously frozen native 32 for that colour, signed rotation and amplitude-matched original other-colour group from prior study. Same frozen 12×64 GEMM shape, including other original BF16 rows replaced by zero only in the post-hoc projection; insist reconstructed native residual and full vocabulary are exactly equal to the cached original for each row. Report unedited, physically restored and edited color and letter logits plus unrestricted argmax. Matching actual BF16 dose >=.01 and 0.90..1.10. Naming primary margin is modal colour minus strongest of other ten; code margin is correct letter minus the other letter.',
    decision='Cluster at noun, within cohort and colour. >=12 and >=80% dose/restore-valid objects per panel. Positive effect requires 99% bootstrap CI entirely positive in both wordings, and (codes) both assignments. Practical equivalence requires every code CI entirely inside [-0.25,+0.25] logit. A nominal positive can also be practically small; report separately. An imprecise or underpowered null leaves semantic reuse open. One token and one late site cannot adjudicate all distributed colour knowledge.')


def code():
    return N.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='颜色命名与代号对照')
    prev=B.read(SRC/'protocol.json');cand=B.read(SRC/'frozen-candidates.json');tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    original={q['id']:q for q in B.rows(SRC/'questions.jsonl') if q['source']=='VG' and q['expected'] in ('green','gray')}
    known={q['noun'] for q in B.rows(B.OUT/'model-objects.jsonl')}
    allvg=B.rows(B.OUT/'photo-classes.jsonl');cn=Counter(q['noun'] for q in allvg)
    objs=list((q,'paired') for q in original.values())
    for q in allvg:
        c=COLORS[int(np.argmax(q['label']))]
        if (c in ('green','gray') and 8<=q['images']<25 and max(q['label'])>=.6 and cn[q['noun']]==1 and q['noun'] not in known
             and re.fullmatch(r"[a-z][a-z '-]{0,50}",q['noun']) and not(set(re.findall(r'[a-z]+',q['noun']))&set(COLORS+['grey']))):
            objs.append((q,'new'))
    rows=[]
    for q,cohort in objs:
        color=COLORS[int(np.argmax(q['label']))]
        for frame in (0,1):
            for assignment in ('name','AB','BA'):
                key=KEYS[assignment=='BA']
                template=FRAMES[frame] if assignment=='name' else FORM[frame].replace('{key}',key)
                text=template.format(noun=q['noun'])
                start=len(template.split('{noun}')[0]);enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
                span=[i for i,(a,b) in enumerate(enc.offset_mapping) if b>start and a<start+len(q['noun'])]
                assert span and len(enc.input_ids)<=N.WIDTH
                target=color if assignment=='name' else assignment[int(color=='gray')]
                rows.append(dict(case_id=f"{cohort}-{q['id']}-{frame}-{assignment}",family_id=q['id'],noun=q['noun'],cohort=cohort,expected=color,answer=target,
                                 label=q['label'],images=q['images'],frame=frame,assignment=assignment,prompt=text,input_ids=enc.input_ids,span=span))
    letters=[[tok.encode(v,add_special_tokens=False)[0] for v in (c,' '+c) if len(tok.encode(v,add_special_tokens=False))==1] for c in 'AB']
    assert all(letters) and not set(letters[0])&set(letters[1])
    choices=B.read(B.OUT/'plan.json')['analysis']['selection']['choices']
    qp=OUT/'questions.jsonl';write_lines(qp,rows);sha=file_sha(qp);v=code()
    rule=RULES|dict(choices=choices,letters=letters,candidates={c:cand[c] for c in ('green','gray')},source_receipt=B.read(SRC/'server-receipt.json')['receipt_sha256'],versions=v)
    p=prev|dict(title='真实物体颜色概念与输出词的区分：同物体绿灰命名和可反转的 A/B 代号',
        objective='同一物体、同一 B39 原生组，替换报告词表后，其因果作用是否保留？',
        principle=RULES['test'],hypothesis='命名时成立的晚层颜色写入，在字母报告中显著减弱或失去可确认的方向。',
        alternatives='编码答案随映射也出现方向一致的阳性干预，或行为、功效和对照尚不足判别。',criteria=RULES['endpoint']+' '+RULES['decision'],
        dataset=prev['dataset']|dict(id='name-vs-counterbalanced-code-photo-colors',case_count=len(rows),questions_file_sha256=sha,content_sha256=sha,
                                    split_manifest_sha256=digest([(q['cohort'],q['family_id'],q['assignment'],q['frame']) for q in rows]),exposure=RULES['sample']),
        acquisition=prev['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in rows]),code_sha256=digest(v),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],targets=[f'B39/U{i}' for i in sorted(set(cand['green']['units']+cand['gray']['units']))],readouts=['last prompt token'],
                         boundary='B39 native post-attention residual, full final-position A, final residual, colour and letter grouped scores. Frozen same-dose interventions only after behavior gate.')),
        analysis=dict(method_version='real-object-color-word-vs-code.v1',selection=rule,scoring_sha256=digest(rule),code_sha256=digest(v),required_artifact_roles=['native_field','questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);save(OUT/'plan.json',p);print(len(rows),digest(p),flush=True)


def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);p=B.read(qp.parent/'protocol.json');s=p['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    assert rid and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256'] and s['versions']==code() and file_sha(qp)==p['dataset']['content_sha256']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='颜色报告词分离原场')
    checked_model_snapshot();choices=s['choices']+s['letters'];cand=s['candidates']
    arts={'sources.zip':'script'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for f in code():z.write(ROOT/f,f)
    def manifest():save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in arts.items()]))
    manifest();start=time.monotonic();results=[];stats={};gates={}
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine();t=m.t
        try:
            chunks=[N.setup(m,qs[i:i+N.BATCH]) for i in range(0,len(qs),N.BATCH)]
            for b in range(40):
                with m.block(b) as layer:
                    for c in chunks:
                        v=c['valid'];x=c['x']['native'].cuda();pos=(v.cumsum(-1)-1).masked_fill(~v,0)
                        mask=v[:,None,None,:]&t.ones(N.WIDTH,N.WIDTH,dtype=t.bool,device='cuda').tril()
                        q,k,val=m.qkv(layer,x,m.rope(x,pos));z=m.attention(layer,q,k,val,mask).reshape_as(x)
                        post=x+layer.self_attn.o_proj(z);h=layer.post_attention_layernorm(post)
                        a=layer.mlp.act_fn(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
                        y=post+layer.mlp.down_proj(a);c['x']['native']=y.cpu()
                        if b==39:
                            c['a']=a[:,-1].cpu();c['post']=post[:,-1].cpu();c['y']=y[:,-1].cpu()
                if not b or (b+1)%5==0:progress('word and code natural',b+1,40,start,m)
            for c in chunks:
                n=len(c['qs']);logits=m.logits(c['y'].cuda());sc=B.logits_info(logits,choices).cpu().tolist();pred=logits.argmax(-1).tolist()
                for i,q in enumerate(c['qs']):
                    ix=COLORS.index(q['expected']) if q['assignment']=='name' else 11+'AB'.index(q['answer'])
                    results.append(dict(case_id=q['case_id'],family_id=q['family_id'],noun=q['noun'],expected=q['expected'],answer=q['answer'],assignment=q['assignment'],frame=q['frame'],cohort=q['cohort'],
                        run_id=rid,input=q['prompt'],scores=[sc[i]],top=[pred[i]],output=m.tok.decode([pred[i]]),correct=pred[i] in choices[ix],missing='No eligible causal panel',restored=None,
                        counterexample=None if pred[i] in choices[ix] else 'First token differs from specified external answer'))
            raw=lambda k:np.concatenate([c[k][:len(c['qs'])].contiguous().view(t.uint16).numpy() for c in chunks])
            np.savez_compressed(w/'all-final-B39.npz',ids=[r['case_id'] for r in results],a=raw('a'),post=raw('post'),y=raw('y'))
            arts['all-final-B39.npz']='native_field';manifest()
            byid={r['case_id']:r for r in results}
            for cohort in ('paired','new'):
                for col in ('green','gray'):
                    cells={};passed=True
                    for frame in (0,1):
                        data=[r for r in results if (r['cohort'],r['expected'],r['frame'])==(cohort,col,frame)]
                        sets={a:{r['family_id'] for r in data if r['correct'] and r['assignment']==a} for a in ('name','AB','BA')}
                        n=len(data)//3;both=len(sets['AB']&sets['BA'])
                        passed &= n>=12 and len(sets['name'])>=.5*n and both>=.6*n and min(len(sets['AB']),len(sets['BA']))>=.7*n
                        cells[str(frame)]=dict(n=n,paired_codes=both,**{k:len(v) for k,v in sets.items()})
                    gates[cohort+'-'+col]=dict(passed=passed,cells=cells)
            write_lines(w/'case_results.jsonl',results);save(w/'conclusion.json',dict(run_id=rid,state='behavior_complete',gates=gates))
            with m.block(39) as l:
                for c in chunks:
                    accepted=[gates[q['cohort']+'-'+q['expected']]['passed'] for q in c['qs']]
                    if not any(accepted):continue
                    a=t.zeros((N.BATCH,N.WIDTH,c['a'].shape[-1]),dtype=t.bfloat16,device='cuda')
                    a[:,-1]=c['a'].cuda();post=c['post'].cuda();ref=c['y'].cuda()
                    native=post+l.mlp.down_proj(a)[:,-1];base_logits=m.logits(ref)
                    originals={};deltas={};groups=[cand[q['expected']] for q in c['qs']]
                    # Only eligible rows are edited, even in batches containing several cohorts.
                    for arm in ('suppress','decoy','physical'):
                        aa=a.clone()
                        for i,(g,ok) in enumerate(zip(groups,accepted)):
                            if ok:
                                idx=g['decoy_units' if arm=='decoy' else 'units']
                                aa[i,-1,idx]=0
                                if arm=='physical':aa[i,-1,idx]=a[i,-1,idx]
                        yy=post+l.mlp.down_proj(aa)[:,-1];d=yy.float()-ref.float()
                        if arm=='suppress':
                            deltas['suppress']=d
                            originals['rotate']=(ref.float()+B.rotate(d)).to(a.dtype)
                        if arm=='decoy':
                            d=d*(N.norm(deltas['suppress'])/N.norm(d).clamp_min(1e-12))[:,None]
                            yy=(ref.float()+d).to(a.dtype)
                        originals[arm]=yy
                    restored=(m.logits(originals['physical'])==base_logits).all(-1)&(native==ref).all(-1)&(originals['physical']==ref).all(-1)
                    extra=[m.logits(originals[arm]) for arm in ARMS[1:]]
                    scr=[B.logits_info(logit,choices).cpu().tolist() for logit in extra];tops=[v.argmax(-1).tolist() for v in extra]
                    dose={arm:N.norm(originals[arm].float()-ref.float()).tolist() for arm in ('suppress','rotate','decoy')}
                    for i,q in enumerate(c['qs']):
                        if not accepted[i]:continue
                        r=byid[q['case_id']];r.update(missing=None,restored=bool(restored[i]),doses={k:v[i] for k,v in dose.items()})
                        r['scores'].extend(v[i] for v in scr);r['top'].extend(v[i] for v in tops)
            rng=np.random.default_rng(B.SEED)
            for panel,g in gates.items():
                if not g['passed']:continue
                cohort,col=panel.split('-')
                for frame in (0,1):
                    for assignment in ('name','AB','BA'):
                        given=[r for r in results if (r['cohort'],r['expected'],r['frame'],r['assignment'])==(cohort,col,frame,assignment)]
                        for ctl in ('rotate','decoy'):
                            eff=[];flips=[0,0]
                            for r in given:
                                d=r['doses'];mag=d['suppress']
                                if not r['restored'] or mag<.01 or not .9<=d[ctl]/mag<=1.1:continue
                                def margin(j):
                                    v=r['scores'][ARMS.index(j)]
                                    if assignment=='name':
                                        ix=COLORS.index(col);return v[ix]-max(w for z,w in enumerate(v[:11]) if z!=ix)
                                    return (v[11]-v[12])*(1 if r['answer']=='A' else -1)
                                eff.append(margin(ctl)-margin('suppress'))
                                for j,k in enumerate(('suppress',ctl)):flips[j]+=r['top'][ARMS.index(k)]!=r['top'][0]
                            ci=None
                            if eff:
                                a=np.array(eff);v=a[rng.integers(len(a),size=(20000,len(a)))].mean(-1);ci=np.quantile(v,[.005,.995]).tolist()
                            valid=len(eff)>=max(12,.8*len(given))
                            stats[f'{panel}-{frame}-{assignment}-{ctl}']=dict(n=len(given),matched=len(eff),mean=float(np.mean(eff)) if eff else None,ci99=ci,positive=bool(valid and ci and ci[0]>0),
                                small=bool(valid and ci and -.25<ci[0] and ci[1]<.25),free_flips=flips)
            write_lines(w/'case_results.jsonl',results);manifest()
            save(w/'conclusion.json',dict(run_id=rid,state='completed',cases=len(results),gates=gates,cells=stats,arms=ARMS,
                edited=sum(r['restored'] is not None for r in results),restored=sum(r['restored'] is True for r in results)))
        finally:m.close()


if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
