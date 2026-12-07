"""Within-object, within-question option reversal in the absence of a colour report."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer

import fallible_native_flip_audit as audit
from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, GpuLease, assert_closed, bounded_engine, checked_dir,
    digest, file_sha, read, save, snapshot, validate_plan, write_questions,
)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
from white_source_shape_field_preflight import lines


HERE=audit.HERE
OUT=HERE/'result/no_report_native_colour_order_v1'
SCRIPT=HERE/'no_report_native_colour_order.py'
METHOD='no-report-native-colour-order.v1'
LIMIT=480
SITES=['noun_end','before_first_option','after_both_options_question_mark','last_prompt_token']
RULE=('All 48 previously open families, two questions, no colour report or intervention. Within each exact question '
      'exchange only the two single-token colour options. Replay all 96 original prompts and 96 new orders. '
      'First 8 pairs must exactly reproduce archived original BF16 vocabulary and identical paired noun and pre-option '
      'states at all 41 boundaries before proceeding. Apply the same checks throughout. Preserve outright failures. '
      'Use previously exposed evaluation 32 families per frame for primary descriptive tests. M is logsumexp white aliases '
      'minus gray. Test positive M(gray or white)-M(white or gray) with sign test ignoring exact zero, p*2<=.05 '
      'in both frames for a last-option preference. Negative direction counted separately. '
      'A firm order reversal has opposite canonical first colours, both top-runner gaps >=.5 and both palette masses >=.8. '
      'Report preference for first vs last option, constant white or gray, and shape-correct controls from the parent. '
      'At least 12 same held families must switch robustly toward the same serial position in both frames with both '
      'archived written-outline answers correct to nominate a group. Save all-layer hidden values at four frozen sites, '
      'full B38 G preactivation, U and product at the answer boundary. These observations carry no causal or colour-truth claim.')


def oldwork():
    loc=read(audit.original.OUT/'run-location.json')
    return Path(read(Path(loc['record'])/'review.json')['scratch'])


def questions(tokenizer):
    base={q['case_id']:q for q in lines(audit.OUT/'questions.jsonl') if q['arm']=='recall'}
    swaps={q['base']:q for q in lines(audit.OUT/'missing-order-pairs.jsonl') if q['arm']=='recall'}
    rows=[]
    for cid,old in base.items():
        new=swaps[cid]
        for name,q in [('original',old),('swapped',new)]:
            text='<|im_start|>user\n'+q['prompt']+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            enc=tokenizer.encode(text,add_special_tokens=False)
            assert enc.ids==q['input_ids']
            start=text.index('One specimen of ')+len('One specimen of ') if old['frame']==0 else text.index('Object name: ')+len('Object name: ')
            assert text[start:start+len(old['noun'])]==old['noun']
            end=start+len(old['noun'])-1
            noun=next(i for i,(lo,hi) in enumerate(enc.offsets) if lo<=end<hi)
            first,second=new['changed_positions']
            mark=text.index(q['choices']+'?')+len(q['choices'])
            mark_id=next(i for i,(lo,hi) in enumerate(enc.offsets) if lo<=mark<hi)
            sites=[noun,first-1,mark_id,len(enc.ids)-1]
            assert sites==sorted(set(sites)) and mark_id>second
            rows.append(dict(case_id=q['case_id'],base=cid,variant=name,family=old['family'],frame=old['frame'],
                       noun=old['noun'],shape=old['shape'],choices=q['choices'],prompt=q['prompt'],input_ids=enc.ids,sites=sites))
    return rows


def launch():
    checked_dir(OUT,3*2**30,operation='同题无颜色报告选项换位及原场')
    cli,ctr=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(ctr)
    assert read(OUT/'initial-search.json')[METHOD]['total']==0
    if (OUT/'run-location.json').exists(): raise ValueError('Run already registered; resume its receipt.')
    assert cli.request('/runs?method='+METHOD+'&limit=2')['total']==0
    parent=cli.request('/runs/'+audit.RUN+'/receipt?verify=true')
    assert parent['readback_verified'] and parent['receipt_sha256']==read(audit.OUT/'readback.json')['receipt_sha256']
    hashes={a['name']:a['sha256'] for a in parent['artifacts']}
    for n in ('questions.jsonl','protocol.json','case_results.jsonl','missing-order-pairs.jsonl'):
        assert file_sha(audit.OUT/n)==hashes[n]
    old=read(oldwork()/'protocol.json')
    src=old['acquisition']
    assert snapshot(MDL)==src['model_snapshot'] and file_sha(MDL/'tokenizer.json')==src['tokenizer_sha256']
    proposal=dict(status='proposed',rule=RULE,prior_receipt=parent['receipt_sha256'],max_gpu_seconds=LIMIT,
                  initial_pairs=8,total_pairs=96,exposure='48 open families across 2 frames',external_participation=False)
    save(OUT/'proposal.json',proposal)
    permission=dict(decision='approved_under_user_standing_delegation',authority='用户已授权自动继续颜色研究及范围内审批',
                    scope='本机 Qwen3-14B BF16 单卡串行，开放材料，最多八分钟，无干预，原锁箱封存',
                    proposal_sha256=file_sha(OUT/'proposal.json'))
    save(OUT/'researcher-decision.json',permission)
    qs=questions(Tokenizer.from_file(str(MDL/'tokenizer.json')))
    assert len(qs)==192
    write_questions(OUT/'questions.jsonl',qs)
    sha=file_sha(OUT/'questions.jsonl')
    code=file_sha(SCRIPT)
    spec=dict(rule=RULE,sites=SITES,proposal=proposal,permission=permission,
              split=read(audit.OUT/'protocol.json')['analysis']['selection']['split'],
              parents=read(audit.OUT/'protocol.json')['analysis']['selection']['parents'],
              baseline=parent['receipt_sha256'],palette=old['analysis']['selection']['palette'],
              dependencies={p.name:file_sha(p) for p in [Path(audit.__file__),Path(audit.original.__file__),
                  HERE/'no_report_order_replay.html',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py']})
    acq=src|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=sha,
        code_sha256=code,entrypoint_sha256=code,environment_sha256=digest(runtime_identity()),
        generation=dict(script_args=['worker'],steps=1,width=src['generation']['width']),
        capture=dict(layers=list(range(41)),readouts=SITES,boundary='hs[0] embedding to hs[40] residual; B38 full native G,U,A at last site; full logits.'))
    plan=old|dict(title='无颜色报告时只交换白灰选项，检验同物首词与逐层状态',objective=RULE,criteria=RULE,
        alternatives='Object priors, question frame, option position and binary forced options.',
        principle='Exact same-frame option crossover with identical native baseline replay and causal-prefix controls.',
        hypothesis='Fixed noun and frame may retain the choice or track option position in both orders.',
        dataset=dict(id='open-no-report-colour-order',revision='v1',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
                     exposure='Previously observed nouns and baselines; 96 missing option orders.',split_manifest_sha256=digest(spec['split'])),
        acquisition=acq,analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(spec),selection=spec,
            required_artifact_roles=['questions','script','protocol','log','case_results','results','native_field','reproducibility']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',cli.preflight(plan))
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=3.,
        archive_decision='new_acquisition',archive_reason='96 missing exact question order swaps, plus same-prompt native baseline and four-site fields.',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=src['model_snapshot'],
        tokenizer_sha256=src['tokenizer_sha256'],seed=src['seed'],script_args=['worker'])
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def native(engine,rows,width,start):
    from long_color_binding import progress
    t=engine.t
    pads=[width-len(r['input_ids']) for r in rows]
    data=t.tensor([[engine.tok.pad_token_id]*p+r['input_ids'] for p,r in zip(pads,rows,strict=True)],device='cuda')
    sites=t.tensor([r['sites'] for r in rows],device='cuda')+t.tensor(pads,device='cuda')[:,None]
    valid=t.arange(width,device='cuda')[None]>=t.tensor(pads,device='cuda')[:,None]
    pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
    mask=valid[:,None,None,:]&t.ones((width,width),device='cuda',dtype=t.bool).tril()
    h=engine.decoder.embed_tokens(data)
    angles=engine.rope(h,pos)
    idx=t.arange(len(rows),device='cuda')[:,None]
    def bits(x): return x.contiguous().view(t.uint16).cpu().numpy()
    history=[bits(h[idx,sites])]
    mlp=[]
    for b in range(40):
        if time.monotonic()-start>=LIMIT-12: raise TimeoutError('GPU limit reserve')
        with engine.block(b) as l:
            outputs=[]
            for off in range(0,len(rows),8):
                sl=slice(off,off+8)
                x=h[sl]
                q,k,v=engine.qkv(l,x,tuple(a[sl] for a in angles))
                head=engine.attention(l,q,k,v,mask[sl])
                post=x+l.self_attn.o_proj(head.reshape_as(x))
                n=l.post_attention_layernorm(post)
                gate=l.mlp.gate_proj(n)
                up=l.mlp.up_proj(n)
                a=l.mlp.act_fn(gate)*up
                if b==38: mlp.append(np.stack([bits(z[:,-1]) for z in (gate,up,a)],axis=1))
                outputs.append(post+l.mlp.down_proj(a))
            h=t.cat(outputs)
            history.append(bits(h[idx,sites]))
        if b%10==0 or b==39: progress('Same question both option orders',b+1,40,start,engine)
    logits=t.cat([engine.logits(h[i:i+8,-1]) for i in range(0,len(rows),8)])
    assert logits.dtype==t.bfloat16 and t.isfinite(logits).all().item()
    return np.stack(history,axis=1),np.concatenate(mlp),bits(logits)


def analyze(rows,spec):
    by={q['case_id']:q for q in rows}
    ref={(q['family'],q['frame']):q for q in lines(audit.OUT/'case_results.jsonl')}
    results=[]
    for q in rows:
        if q['variant']!='original':continue
        other=by[q['case_id']+'-swapped']
        pair=sorted((q,other),key=lambda r:r['choices']=='gray or white')
        a,b=[r['observed'] for r in pair]
        comp=audit.compare(a,b)
        results.append(dict(family=q['family'],noun=q['noun'],frame=q['frame'],cohort='test' if q['family'] in spec['split']['test'] else 'fit',
            arms=[r['case_id'] for r in pair],prompts=[r['prompt'] for r in pair],state_files=[(r['file'],r['row']) for r in pair],
            observed=[a,b],sites=q['sites'],hs_rms=other['hs_rms'],b38=other['b38_sample'],contrast=comp,
            shape_ok=ref[q['family'],q['frame']]['scores']['shape']['shape_correct']))
    held=[r for r in results if r['cohort']=='test']
    panels={}
    for frame in (0,1):
        rs=[r for r in held if r['frame']==frame]
        cs=[r['contrast'] for r in rs]
        ds=np.array([c['margin_change'] for c in cs])
        p=float(binomtest(int(sum(ds>0)),int(sum(ds!=0)),.5,alternative='greater').pvalue) if any(ds!=0) else 1.
        panels[str(frame)]=dict(**audit.counts(cs),positive=int(sum(ds>0)),negative=int(sum(ds<0)),zero=int(sum(ds==0)),
            median_delta=float(np.median(ds)),corrected_p=min(1.,p*2),
            all_directions=dict(Counter(c['direction'] for c in cs)))
    both={}
    for direction in ('white→gray','gray→white'):
        both[direction]=[f for f in spec['split']['test'] if all(r['contrast']['robust'] and r['contrast']['direction']==direction and r['shape_ok'] for r in held if r['family']==f)]
    assert len(held)==64 and len(results)==96
    return results,dict(held=panels,robust_both=both,nomination=any(len(v)>=12 for v in both.values()),
                        last_option_margin_gate=all(p['corrected_p']<=.05 for p in panels.values()))


def compute():
    import torch
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(OUT/'protocol.json')
    spec=plan['analysis']['selection']
    assert spec['permission']==read(OUT/'researcher-decision.json') and file_sha(OUT/'proposal.json')==spec['permission']['proposal_sha256']
    assert file_sha(Path(__file__))==plan['entrypoint_sha256'] and file_sha(qp)==plan['dataset']['questions_file_sha256']
    for name,sha in spec['dependencies'].items():
        assert file_sha((HERE.parent/'glm5' if name=='kv_bf_q14.py' else HERE)/name)==sha
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    qs=lines(qp)
    rows,extras=[],[]
    def keep(name,role='reproducibility',retention='core'):
        extras.append(dict(path=name,role=role,retention=retention))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=extras))
    for n in ('initial-search.json','proposal.json','researcher-decision.json'):
        shutil.copyfile(OUT/n,work/n);keep(n)
    shutil.copyfile(HERE/'no_report_order_replay.html',work/'no_report_order_replay.html')
    keep('no_report_order_replay.html')
    print('0/192 native prompts; 8 minute ceiling, technical batch 16 rows.',flush=True)
    old={}
    for n,h in next(iter(v for v in spec['parents'].values() if 'clean-000.npz' in v['files']))['files'].items():
        if not n.startswith('clean-'):continue
        path=oldwork()/n
        assert file_sha(path)==h
        with np.load(path,allow_pickle=False) as z:
            for cid,l in zip(z['case_ids'].tolist(),z['clean'],strict=True):
                if cid.endswith('-recall'):old[cid]=l.copy()
    used=[4330,6499,14472,8506,11498,11653,16667,15673]
    start=time.monotonic()
    with GpuLease(),torch.inference_mode():
        engine=bounded_engine(Engine)()
        try:
            for offset in [0,*range(16,len(qs),48)]:
                batch=qs[offset:offset+(16 if offset==0 else 48)]
                fields,mlp,logits=native(engine,batch,plan['acquisition']['generation']['width'],start)
                for j in range(0,len(batch),8):
                    chunk=batch[j:j+8]
                    name=f'fields-{offset+j:03}.npz'
                    s=slice(j,j+8)
                    np.savez_compressed(work/name,ids=[q['case_id'] for q in chunk],sites=[q['sites'] for q in chunk],
                                        hs=fields[s],b38_G_U_A=mlp[s],logits=logits[s])
                    keep(name,'native_field','important')
                    for i,q in enumerate(chunk,j):
                        z=logits[i]
                        sc=audit.original.score(z,spec['palette'],q['shape'])
                        x=(z.astype(np.uint32)<<16).view(np.float32)
                        win=sc['top'];v=float(x[win]);x[win]=-np.inf
                        runner=int(x.argmax())
                        row={**q,'observed':dict(**sc,runner=runner,gap=v-float(x[runner]),top_logit=v,runner_logit=float(x[runner])),
                             'file':name,'row':i-j}
                        if q['variant']=='original':
                            row['native_replay_exact']=np.array_equal(z,old[q['base']])
                        else:
                            assert batch[i-1]['case_id']==q['base']
                            row['prefix_exact']=np.array_equal(fields[i,:,:2],fields[i-1,:,:2])
                            def decode(a):return (a.astype(np.uint32)<<16).view(np.float32)
                            row['hs_rms']=np.sqrt(np.mean((decode(fields[i])-decode(fields[i-1]))**2,axis=-1)).tolist()
                            row['b38_sample']={str(u):dict(original=decode(mlp[i-1,:,u]).tolist(),swapped=decode(mlp[i,:,u]).tolist()) for u in used}
                        rows.append(row)
                    write_questions(work/'case_results.jsonl',rows)
                    if any(not r.get('native_replay_exact',True) or not r.get('prefix_exact',True) for r in rows):
                        raise ValueError('Native vocabulary or pre-option controls did not match; see preserved per-item flags.')
                progress('Verified order and replay rows',len(rows),len(qs),start,engine)
        finally:engine.close()
    seconds=time.monotonic()-start
    results,summary=analyze(rows,spec)
    write_questions(work/'matched-pairs.jsonl',results);keep('matched-pairs.jsonl','derived')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=(HERE/'no_report_order_replay.html').read_text(encoding='utf8')
    payload=json.dumps(results,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (work/'order-3d.html').write_text(template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',payload),encoding='utf8')
    keep('order-3d.html','derived')
    save(work/'conclusion.json',dict(terminal='completed',pairs=len(results),exact_originals=96,exact_prefix_pairs=96,
                                    gpu_seconds=seconds,scope='open forced choice with no report; colour truth and causation untested',**summary))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='launch':sys.exit(launch())
    if mode=='compute':compute()
    elif mode=='worker':
        try:subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=LIMIT,check=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as err:
            work=Path(os.environ['AI2050_TEST_WORK_DIR'])
            rows=lines(work/'case_results.jsonl') if (work/'case_results.jsonl').exists() else []
            save(work/'conclusion.json',dict(terminal='interrupted',retained_rows=len(rows),reason=type(err).__name__,detail='See output.log and row-level identity flags.'))
            raise
