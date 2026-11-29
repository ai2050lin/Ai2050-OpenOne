"""When does the native first-token preference persist at an answer position across blocks?"""
from collections import Counter
from functools import partial
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
import numpy as np
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(PROJECT/'tests/gpt5'),str(PROJECT/'tests/glm5'),str(PROJECT)]
from flower_native_choice_endpoint import OUT as END,WORK,PRIOR,ROOT,RESULT,Client,read,rows,save,write_lines,file_sha,digest,COLORS,checked_dir,validate_plan,normalized
from fresh_suffix_pairs import B,P,S,versions as original_versions
from deploy.test_archive_client import runtime_identity
from tools.power_analysis import check_phase

OUT=RESULT/'flower_choice_depth_v1';ENTRY=ROOT/'tests/gpt5/flower_choice_depth.py'
METHOD='actual-name-colour-sustained-depth.v1'
WHY='补采同一发现原题未保存的答案位置逐块注意力后与 MLP 后残差，用全词表及冻结的十一色读出定位何时持续领先，比较稳定错答、正确与严格改选。'
STEPS=['embed']+[f'B{b}/{x}' for b in range(40) for x in ('attn','mlp')]
RULE=dict(material='Only the 196 previously exposed discovery prompts from 3184 (98 species, 49 paired genera, two wordings). Questions, IDs, position, original model/tokenizer, native BF16 and batch8 x width80 must match. Inspect prior runs for exact input token sequences and their residual capture boundaries; different plants and phrasing are not same-question data. No reserved materials or new generation. Acquire only complete 5120-dim residual at LAST input token at embedding and immediately after each attention or MLP residual addition (81 ordered boundaries). Preserve sources, input offsets, previous full free outputs and endpoint controls. Single GPU serial. 1 GiB estimated incremental storage including staged archive; no full-vocabulary per layer saved. Claims restricted to the exposed material.',
    lens='At each boundary apply same native final RMSNorm and complete 151936-token output head, with 8-row shape. Store top and runner token (native lowest-ID tie break), top margin and tie count, eleven spelling-pooled scores and the retrospective actual final token and final fixed runner-up from the endpoint archive. Final-vs-strongest-other margin is the native final token score minus max over all other tokens. If top is the final token use native top-two margin, else score(final)-score(top). Historical target not an input to any early prediction. Early lenses are hypothetical readouts; layerwise score change mixes nonlinear normalization and residual updates.',
    audit='Require 196/196 exact tokenization, position, saved B39 post-attention and post-MLP residual BF16 bits, and all float32 scores of 11 archived spelling groups + native full-vocab top and ties + TOP logits retained in Phase 3186 at both endpoints. Check all at y and x. Full layer order and shapes required. If any fail, keep raw diagnostics without group or predictive inference. 196 already exposed prompts cannot establish generalization or causal edges.',
    onset='Retrospective first boundary after which a lead is maintained at ALL remaining measured boundaries, for exact native final first token (a deterministic winner, b unique strictly positive gap, c gap>=1), and for actual complete basic colour among 11 spelling groups (unique or >=1). Missing if final boundary fails the threshold. Leading then dropping out is not sustained. Record first-ever hit and number of subsequent exits, plus full native series. Report by wording and stable across-phrase correct or stable identical wrong word, other cases, strict last change and tie separately. Record prompt-part/flower identity and both words. Pair-level counts and case medians descriptive, no independent hypothesis test.',
    forecast='Freeze a screening forecast at B32 MLP. Choose modal colour from post-MLP colour-group winners at B30/B31/B32, ties prefer latest. This rule can only see those 3 prefix states and the global colour vocabulary. Compare actual COMPLETE word to B32 raw full-vocab winner, B32 pooled winner, frozen external same-genus mode, and other-phrasing genus-pair-excluded modal and spelling choices from 3185. Predeclared group descriptive gate in both wordings: 26 genus pairs and 8 actual differing pairs minimum; >=.75 complete-word accuracy and >=.55 both-correct on actual differing pairs; improves each baseline by >=.05 with conditional paired-genus bootstrap 99% simultaneous minimum lower bound above zero (10000 resamples, seed 3187). No fit, parameters or thresholds tuned on these outcomes. Pass authorizes only a future new-family validation. No perturbation; prior B37 and B39 routes remain closed.')


def versions():
    names=['name_choice_crossfit.py','flower_native_choice_endpoint.py',ENTRY.name]
    return original_versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in names}


def history(token):
    checked_dir(OUT,2**30,operation='同题逐块残差采前查重')
    cl=Client(token_file=token);hits=[]
    for k,q in [('method',METHOD),('q','全词表'),('q','稳定领先'),('q','跨层'),('q','属名'),('q','花色'),('q','末层原值')]:
        d=cl.request('/runs?'+urlencode({k:q,'limit':40}));hits.append(dict(query=q,n=d['total'],items=[{k:r.get(k) for k in ('id','title','reason')} for r in d['items']]))
    if hits[0]['n']:raise ValueError('Existing method already indexed')
    materials={}
    rg=RESULT/'routine-work/run-nqs49n29';lhs=read(rg/'server-receipt.json')
    for tag,path,rid,names in [
        ('native',WORK,read(WORK/'server-receipt.json')['run_id'],['protocol.json','case_results.jsonl',*[f'discovery-{i}-B39.npz' for i in (0,96,192)]]),
        ('endpoint',END,read(END/'closeout.json')['run'],['conclusion.json','case_results.jsonl',*read(END/'conclusion.json')['files']]),
        ('forecast',PRIOR,read(PRIOR/'closeout.json')['run'],['questions.jsonl','protocol.json','case_results.jsonl']),
        ('other',rg,lhs['run_id'],['questions.jsonl','protocol.json','discovery-0-B00-04.npz'])]:
        ack=cl.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
        if tag in ('endpoint','forecast'):assert ack['receipt_sha256']==read(path/'closeout.json')['receipt']
        official={a['name']:a['sha256'] for a in ack['artifacts']};chosen={k:official[k] for k in names};assert all(file_sha(path/k)==v for k,v in chosen.items())
        materials[tag]=dict(id=rid,work=path.relative_to(ROOT).as_posix(),receipt=ack['receipt_sha256'],files=chosen,native_names=[k for k in official if k.endswith('.npz')])
    qs=rows(PRIOR/'questions.jsonl');keys={tuple(q['input_ids']) for q in qs};assert len(keys)==196
    main=read(WORK/'protocol.json')['acquisition'];matches=[];scanned=0
    for qp in sorted((RESULT/'routine-work').glob('*/questions.jsonl')):
        pp=qp.parent/'protocol.json'
        if not pp.exists():continue
        p=read(pp)['acquisition']
        if any(p.get(k)!=main[k] for k in ('model_snapshot','tokenizer_sha256')):continue
        scanned+=1;common=set()
        with qp.open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                if row.get('stage') in ('confirm','reserve','lockbox'):continue
                tok=row.get('input_ids')
                if isinstance(tok,list) and all(isinstance(i,int) for i in tok) and tuple(tok) in keys:common.add(tuple(tok))
        if common:matches.append(dict(work=qp.parent.name,matching=len(common),native=[f.name for f in qp.parent.glob('*.npz')],capture=p['capture']))
    old_overlap=sum(tuple(q.get('input_ids',[])) in keys for q in rows(rg/'questions.jsonl') if q.get('stage')=='discovery')
    save(OUT/'history.json',dict(hits=hits,sources=materials,matched_runs=matches,scanned=scanned,old_discovery_token_overlap=old_overlap,increment=WHY))
    print('History',scanned,'stored runs; exact prompt overlaps',[(x['work'],x['matching']) for x in matches], 'old quartet overlap',old_overlap,flush=True)


def freeze():
    from transformers import AutoTokenizer
    h=read(OUT/'history.json');assert {r['work'] for r in h['matched_runs']}=={WORK.name} and not h['old_discovery_token_overlap']
    qp=OUT/'questions.jsonl';shutil.copyfile(PRIOR/'questions.jsonl',qp);qs=rows(qp)
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    for q in qs:
        assert q['stage']=='discovery' and q['input_ids']==tok(q['actual_input'],add_special_tokens=False).input_ids and q['position']=='last prompt token'
    old=read(WORK/'protocol.json');v=versions();sha=file_sha(qp)
    sel=dict(versions=v,history=file_sha(OUT/'history.json'),choices=old['analysis']['selection']['choices'],rules=RULE,steps=STEPS,
        power=check_phase(.35,len({q['family_id'] for q in qs}),.40),batch=8,width=80)
    hcode=file_sha(ENTRY)
    plan=old|dict(title='同一道真实学名题，何时已持续偏向最终答色？逐块原生全词表读出',objective=WHY,principle=RULE['lens'],criteria=RULE['audit']+' '+RULE['forecast'],
        hypothesis='部分稳定错误的选色会早于末层并持续领先，多层一致性可能优于单层的直接读出。',alternatives='提前领先后再次反转、措辞与同属先验、最终读出直接投到早期层时失真。',entrypoint_sha256=hcode,execution_args=['collect'],
        dataset=old['dataset']|dict(id=METHOD,case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([[q['family_id'],q['frame']] for q in qs]),exposure=RULE['material']),
        acquisition=old['acquisition']|dict(entrypoint_sha256=hcode,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],batch=8,width=80,one_original_prefill=True,new_decode=False),
            capture=dict(layers=list(range(40)),readouts=['last prompt token only'],boundary=RULE['material'])),
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field','evidence']))
    validate_plan(plan);save(OUT/'plan.json',plan)


def capture(m,qs):
    n=len(qs);field=np.empty((n,len(STEPS),5120),np.uint16);seen=np.zeros((n,len(STEPS)),bool)
    real_block=m.block
    def store(x,j,step):
        how=min(8,n-j)
        assert how>0 and not seen[j:j+how,step].any()
        field[j:j+how,step]=x[:how].detach().contiguous().view(m.t.uint16).cpu().numpy()
        seen[j:j+how,step]=True
    @contextmanager
    def observed(b):
        with real_block(b) as layer:
            counters=[0,0]
            def hook(index):
                def receive(mod,inputs):
                    store(inputs[0][:,-1],8*counters[index],2*b+index);counters[index]+=1
                return receive
            # At block entry QKV calls the native input norm. The MLP norm receives
            # the residual immediately after attention; neither hook edits a tensor.
            a=layer.input_layernorm.register_forward_pre_hook(hook(0))
            z=layer.post_attention_layernorm.register_forward_pre_hook(hook(1))
            try:yield layer
            finally:a.remove();z.remove()
            assert counters==[(n+7)//8]*2
    with patch.object(m,'block',observed):
        original=S.forward(m,qs,{q['case_id']:[] for q in qs},True)
    for i,row in enumerate(original):store(row['y'],8*i,80)
    assert seen.all()
    return field


def read_fields(m,field,qs,src,choices):
    t=m.t;n=len(qs)
    metrics={k:np.zeros((n,81),dtype=dt) for k,dt in [('top',np.int32),('runner',np.int32),('ties',np.int32),
        ('gap',np.float32),('actual_margin',np.float32),('pair_margin',np.float32)]}
    metrics['pooled']=np.empty((n,81,len(choices)),np.float32)
    check={'before':[],'after':[]}
    for i in range(0,n,8):
        segment=qs[i:i+8];nn=len(segment);index=np.pad(np.arange(i,i+nn),(0,8-nn),mode='edge')
        data=t.from_numpy(field[index]).view(t.bfloat16).cuda()
        rr=[src[qs[ix]['case_id']] for ix in index];winner=t.tensor([r['last'] for r in rr],device='cuda')[:,None]
        final_runner=t.tensor([r['runner_after'] for r in rr],device='cuda')[:,None]
        with np.load(END/rr[0]['source_batch'],allow_pickle=False) as ep:
            assert ep['ids'].tolist()==[r['case_id'] for r in rr[:nn]]
            endbits={k:ep[k] for k in ('before','after')}
        for j in range(81):
            logits=m.logits(data[:,j].contiguous())
            top=logits.argmax(1,keepdim=True);max1=logits.gather(1,top);tie=(logits==max1).sum(1)
            hidden=logits.clone();hidden.scatter_(1,top,-t.inf);runner=hidden.argmax(1,keepdim=True)
            gap=(max1-hidden.gather(1,runner)).float().flatten()
            win=logits.gather(1,winner).float();maxother=t.where(top==winner,logits.gather(1,runner),max1).float()
            pair=win-logits.gather(1,final_runner).float()
            measured=dict(top=top.flatten(),runner=runner.flatten(),ties=tie,gap=gap,actual_margin=(win-maxother).flatten(),pair_margin=pair.flatten(),
                          pooled=B.logits_info(logits,choices))
            for k,val in measured.items():metrics[k][i:i+nn,j]=val[:nn].cpu().numpy()
            if j in (79,80):
                key='before' if j==79 else 'after'
                bits=logits[:nn].contiguous().view(t.uint16).cpu().numpy()
                check[key].extend((bits==endbits[key]).all(1).tolist())
    return metrics,check


def sustained(mask):
    last=np.flatnonzero(~mask)
    i=int(last[-1]+1) if len(last) else 0
    return i if i<len(mask) else None


def features(q,r,array,i,m,other,prior):
    top=array['top'][i];pool=array['pooled'][i];win=pool.argmax(1)
    label=COLORS.index(r['word']) if r['word'] in COLORS else None
    if label is None:cgap=None
    else:
        all_other=np.arange(len(COLORS))!=label;cgap=pool[:,label]-pool[:,all_other].max(1)
    exact=top==r['last'];margin=array['actual_margin'][i]
    first=np.flatnonzero(exact);onsets=dict(exact=sustained(exact),unique=sustained(exact&(margin>0)),one=sustained(exact&(margin>=1)),
        colour=sustained(cgap>0) if cgap is not None else None,colour_one=sustained(cgap>=1) if cgap is not None else None)
    def word_at(b):return normalized(m.tok.decode([int(top[2*b+2])],skip_special_tokens=False))
    winners=[int(win[2*b+2]) for b in (30,31,32)]
    vote=max(reversed(winners),key=winners.count)
    predictions=dict(vote=COLORS[vote],direct=word_at(32),pool=COLORS[winners[-1]],genus=q['baselines']['genus'],
        modal=prior['predictions']['modal'],spelling=prior['predictions']['spelling'])
    kind='stable_correct' if r['word']==r['reference']==other['word'] else 'stable_wrong' if r['word']==other['word'] else 'wording_varied'
    return dict(case_id=q['case_id'],family=q['family_id'],name=q['noun'],frame=q['frame'],reference=r['reference'],actual=r['word'],
        text=r['output'],tokens=r['generated_ids'],eos=r['eos'],final_id=r['last'],competitor_id=r['runner_after'],final_token=m.tok.decode([r['last']]),
        competitor=m.tok.decode([r['runner_after']]),stratum=kind,last_change=r['category'],unique_endpoints=r['unique_endpoints'],
        endpoint_tie=r['ties_after']>1,sustained=onsets,first=int(first[0]) if len(first) else None,
        exits=int(np.count_nonzero(exact[:-1]&~exact[1:])),predictions=predictions)


def describe(recs):
    def stats(group):
        v={}
        for k in ('exact','unique','one','colour','colour_one'):
            x=[r['sustained'][k] for r in group if r['sustained'][k] is not None]
            v[k]=dict(n=len(x),unreached=len(group)-len(x),median=float(np.median(x)) if x else None,
                earliest=min(x) if x else None,latest=max(x) if x else None)
        return dict(cases=len(group),families=len({r['family'] for r in group}),onsets=v,
            left_after_first=sum(r['exits']>0 for r in group))
    summaries={}
    for k in ['all','stable_correct','stable_wrong','wording_varied','strict_last_switch','final_tie']:
        filt={'all':lambda r:True,'strict_last_switch':lambda r:r['last_change']=='different_colour' and r['unique_endpoints'],
            'final_tie':lambda r:r['endpoint_tie']}.get(k,lambda r:r['stratum']==k)
        rs=[r for r in recs if filt(r)];summaries[k]=[stats([r for r in rs if r['frame']==fr]) for fr in (0,1)]
    gates=[];controls=['direct','pool','genus','modal','spelling']
    for fr in (0,1):
        rs=[r for r in recs if r['frame']==fr];families=sorted({r['family'] for r in rs});pairs=[[r for r in rs if r['family']==f] for f in families]
        assert all(len(v)==2 for v in pairs)
        different=np.array([a['actual']!=b['actual'] for a,b in pairs]);scores={};hits={}
        for k in ['vote',*controls]:
            h=np.array([[r['predictions'][k]==r['actual'] for r in pair] for pair in pairs])
            scores[k]=dict(hits=int(h.sum()),diff_both=int(h[different].all(1).sum()));hits[k]=h.mean(1)
        diff=np.stack([hits['vote']-hits[k] for k in controls],axis=1);rng=np.random.default_rng(3187+fr)
        draws=rng.integers(len(pairs),size=(10000,len(pairs)));lower=float(np.quantile(diff[draws].mean(1).min(1),.01))
        passed=bool(len(pairs)>=26 and different.sum()>=8 and scores['vote']['hits']>=.75*len(rs) and
                    scores['vote']['diff_both']>=.55*different.sum() and diff.mean(0).min()>=.05 and lower>0)
        gates.append(dict(frame=fr,passed=passed,n=len(rs),different=int(different.sum()),scores=scores,lower=lower,
                          advantages=dict(zip(controls,diff.mean(0).tolist()))))
    return summaries,gates


def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from long_color_binding import progress
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2**30,operation='补采同原题的逐块残差与原生输出摘要')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);rid=read(qp.parent/'review.json')['server_run_id']
    assert s['versions']==versions() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256']
    h=read(OUT/'history.json');assert file_sha(OUT/'history.json')==s['history']
    for entry in h['sources'].values():assert all(file_sha(ROOT/entry['work']/n)==v for n,v in entry['files'].items())
    ep={r['case_id']:r for r in rows(END/'case_results.jsonl')};prior={r['case_id']:r for r in rows(PRIOR/'case_results.jsonl')}
    others={(r['name'],r['frame']):r for r in ep.values()}
    P.checked_model_snapshot();start=time.monotonic();all_metrics=[];verified=[];recs=[]
    art={'history.json':'evidence','sources.zip':'reproducibility'};shutil.copyfile(OUT/'history.json',w/'history.json')
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as stream:
        for name in s['versions']:stream.write(ROOT/name,name)
    report=dict(run=rid,state='running')
    def flush():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in art.items()]))
        write_lines(w/'case_results.jsonl',recs);save(w/'conclusion.json',report)
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'BATCH',8),patch.object(S,'WIDTH',80):
        m=Engine()
        try:
            for start_ix in (0,96,192):
                group=qs[start_ix:start_ix+96];ids=[q['case_id'] for q in group]
                field=capture(m,group)
                with np.load(WORK/f'discovery-{start_ix}-B39.npz',allow_pickle=False) as raw:
                    assert raw['ids'].tolist()==ids
                    before=(raw['post']==field[:,79]).all(1);after=(raw['y']==field[:,80]).all(1)
                for j in range(0,79,10):
                    name=f'answer-residual-{start_ix:03}-{j:02}.npz';js=np.arange(j,min(79,j+10))
                    np.savez_compressed(w/name,ids=ids,steps=js,bits=field[:,js,:]);art[name]='native_field'
                metrics,check=read_fields(m,field,group,ep,s['choices'])
                for i,q in enumerate(group):
                    src=ep[q['case_id']];row=features(q,src,metrics,i,m,others[(q['noun'],1-q['frame'])],prior[q['case_id']])
                    row['verified']=dict(post_bits=bool(before[i]),final_bits=bool(after[i]),post_vocab=check['before'][i],final_vocab=check['after'][i],
                        tokenization=m.tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'],
                        post_and_final_pools=np.array_equal(metrics['pooled'][i,-2:],np.array(src['colour_scores'])),
                        top_ties=all(metrics['top'][i,j]==src[k] and metrics['ties'][i,j]==src[t] for j,k,t in [(79,'first','ties_before'),(80,'last','ties_after')]))
                    row['verified']={k:bool(v) for k,v in row['verified'].items()};verified.append(all(row['verified'].values()));recs.append(row)
                all_metrics.append(metrics);flush();progress('Added native answer-boundary fields and full-vocab lenses',len(recs),len(qs),start,m)
        finally:m.close()
    data={k:np.concatenate([a[k] for a in all_metrics]) for k in all_metrics[0]}
    np.savez_compressed(w/'boundary-competition.npz',ids=[r['case_id'] for r in recs],steps=STEPS,**data)
    art['boundary-competition.npz']='evidence';desc,gates=describe(recs)
    report.update(state='completed',verified=sum(verified),audit=all(verified),n=len(recs),families=len({r['family'] for r in recs}),
        onsets=desc,gates=gates,forecast_passed=all(verified) and all(g['passed'] for g in gates),
        source_run=h['sources']['native']['id'],fields_added=79,old_quartet_overlap=h['old_discovery_token_overlap'],model_forwards='one prefill per already exposed prompt with batch padding',new_free_answers=0)
    flush();print('Endpoint-verified',sum(verified),'/',len(recs),'B32 vote gates',[g['passed'] for g in gates],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:{'freeze':freeze,'collect':collect}[sys.argv[1]]()
