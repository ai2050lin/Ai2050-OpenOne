"""Compare the frozen twelve-colour-unit readout to equal-size, activation-matched native units."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np

REPO=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
HERE=REPO/'tests/gpt5';sys.path[:0]=[str(HERE),str(HERE.parent/'glm5'),str(REPO)]
import fixed_colour_format_competition as prior
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Client,Center,GpuLease,assert_closed,bounded_engine,
    parent_receipt,read,save,digest,file_sha,readback,snapshot,validate_plan,checked_dir,write_questions)
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as routine
from threadpoolctl import threadpool_limits

PARENT=prior.OUT
FIXED=prior.FIXED
OUT=PARENT.parent/'fixed_colour_matched_units_v1'
METHOD='fixed-colour-matched-units.v1'
SCRIPT=HERE/'fixed_colour_matched_units.py'
VIEW=SCRIPT.with_suffix('.html')
QA=HERE.parent/'gpt5_temp/check_fixed_colour_matched_units.cjs'
LIMIT={'technical':120,'remaining':360}
SEED=3748
GROUPS=64
RULE=dict(question='Can other units matched on the training distribution reproduce the twelve fixed units’ improvement when predicting which basic colour is actually emitted, using the same cross-parent and cross-wording examples?',
    material='Use only the union of Phase 3747 already scored validation/test inputs and their actual training IDs, original fixed geometry 12x64. Reuse exact 12-unit G/U/A, model answers and predictions. Fill only missing full-width post-SwiGLU A at B36/B39 before down projection and only at last input position. Recreate the original train,validation,test batching with original filler rows; never count filler rows. Verify a whole original training packet first, use its required rows subsequently without a duplicate forward. Exact old top ID, eleven scores, G/U/A at twelve frozen units required for every retained observation; on mismatch stop that stage and withhold prediction comparisons.',
    matching='Within each distinct previously frozen training-ID roster exclusively, fit-match each candidate with units from its own layer, excluding all original candidates in that layer. Use RMS in [0.8,1.2] times the candidate RMS and absolute frequency difference <=0.10 for |A|>=1. Preserve the pool for every candidate. Full-support gate >=16 eligible alternatives for EACH candidate. Without altering calipers, also report a separate descriptive low-capacity panel when every candidate has at least one alternative and a distinct-unit assignment exists. No comparison for impossible assignments. 64 deterministic seeded panels, with distinct units inside each layer per panel; reuse between panels allowed, report actual uniqueness. No held inputs, targets, accuracy, category or validation rank for matching.',
    prediction='Reuse the Phase 3747 per-question training IDs, baseline variables and frozen ridge classifier with unit penalty, unpenalized intercept, training-only standardization, and unchanged class order. Reproduce all existing lookup scores and predictions for baseline, B36, B39, joint before benchmarking. Use a simultaneous bank of 64 panels with seed derived from roster, panel, and layer. Same-coverage comparison for candidate, baseline, and control panels. Report integer correct, per-colour counts, balanced recall, control median and 95th nearest-rank percentile, family denominators and excluded rows separately. Primary conditional hue, format secondary. Show each old split/frame. Candidate specificity within this retrospective design only if every hue row has full support, candidate strictly beats 95th percentile for pooled micro and balanced accuracy AND beats median accuracy in all four split/frame cells. No formal new family, no causal intervention. Failure of support is informative.',
    resources='CUDA budget 120+360 seconds maximum with one model at a time. No retries or fresh lockbox inputs. Archive open fields, matched IDs, counterexamples, excluded and non-comparable questions; zero new behaviour tests beyond identity checks.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    matches={};relevant={}
    for key,term in [('method',METHOD),('q','固定批形'),('q','CoDa'),('q','激活匹配'),('q','同层匹配'),('q','真实物体'),('q','固定形状')]:
        rr=cli.request('/runs?'+urlencode({key:term,'limit':100}))
        matches[term]=dict(total=rr['total'],runs=[[r['id'],r['plan']['title']] for r in rr['items']])
        for r in rr['items']:
            spec=r['plan']['acquisition'];gen=spec.get('generation',{})
            if gen.get('width')==64 and gen.get('batch')==12:
                relevant[r['id']]=dict(title=r['plan']['title'],capture=spec.get('capture'),state=r['state'])
    proof={}
    for dr,names in [(PARENT,('protocol.json','questions.jsonl','case_results.jsonl','forecasts.jsonl','native.jsonl','conclusion.json')),
                     (FIXED,('protocol.json','test.py','questions.jsonl','case_results.jsonl','training-attribution.npz','validation.npz','test.npz'))]:
        proof[dr.name]=parent_receipt(cli,dr,names)
    assert all(x['status']=='current_center_verified' for x in proof.values())
    for rid,record in relevant.items():
        if record['state']=='completed':
            receipt=cli.request('/runs/'+rid+'/receipt')
            record['files']=[a['name'] for a in receipt['artifacts'] if a.get('role')=='native_field' or a['name'].endswith('.npz')]
    header={}
    for n in ('training-attribution','validation','test'):
        with np.load(FIXED/(n+'.npz'),allow_pickle=False) as z:
            header[n]={k:list(z[k].shape) for k in z.files}
    # Compare original input sets against local archived manifests; read only plan metadata before
    # identifying a verified matching acquisition, never read unopened confirmation inputs.
    seen=[]
    snap=read(FIXED/'protocol.json')['acquisition']['model_snapshot']
    for f in list(PARENT.parent.glob('*/protocol.json'))+list((PARENT.parent/'routine-work').glob('*/protocol.json')):
        if any(w in str(f.parent).lower() for w in ('lockbox','sealed','c022','confirmation')):continue
        if f.parent.name in ('tmp','offload') or not (f.parent/'server-receipt.json').is_file():continue
        try:p=read(f);a=p['acquisition'];g=a['generation']
        except (ValueError,KeyError,TypeError):continue
        if g.get('width')!=64 or g.get('batch')!=12 or a.get('model_snapshot')!=snap:continue
        receipt=read(f.parent/'server-receipt.json')
        seen.append(dict(run_id=receipt['run_id'],dataset=p['dataset']['id'],title=p['title'],
            capture=a.get('capture'),files=[v['name'] for v in receipt['artifacts'] if v['role']=='native_field' or v['name'].endswith('.npz')]))
    audit=dict(matches=matches,parents=proof,matching_center_layout=relevant,matching_local_layout=seen,
        original_array_shapes=header,query_scope='Accessible archive metadata, parent files and indexed run searches; unindexed private data not assumed absent.')
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',audit)
    print('Verified parents;',len(relevant),'indexed /',len(seen),'local matching layout manifests.',flush=True)


def forecast_rows():
    return [r for r in prior.lines(PARENT/'forecasts.jsonl') if 'predictions' in r]


def inventory(required):
    proof=read(OUT/'centre-search.json')
    roots={r['run_id'] for r in proof['matching_local_layout']}
    source=prior.lines(PARENT/'questions.jsonl')
    need={(r['prompt'],tuple(r['input_ids'])):r['case_id'] for r in source if r['case_id'] in required}
    assert len(need)==len(required)
    findings=[];hits=[]
    for loc in list(PARENT.parent.glob('*/server-receipt.json'))+list((PARENT.parent/'routine-work').glob('*/server-receipt.json')):
        receipt=read(loc)
        if receipt['run_id'] not in roots:continue
        dr=loc.parent
        kinds={'a','activation','activations','A_bf16','clean_A','gua','gua36','gua39','a36','a39','A36','A39'}
        qpath=dr/'questions.jsonl'
        if not qpath.exists():continue
        intersect={}
        for q in prior.lines(qpath):
            if not isinstance(q,dict) or not isinstance(q.get('input_ids'),list):continue
            key=(q.get('prompt') or q.get('actual_input') or q.get('input'),tuple(q['input_ids']))
            if key in need:intersect[q['case_id']]=need[key]
        for art in receipt['artifacts']:
            f=dr/art['name']
            if not f.name.endswith('.npz') or not f.is_file():continue
            fields={}
            with ZipFile(f) as zipf:
                for member in zipf.namelist():
                    key=member.removesuffix('.npy')
                    if key not in kinds:continue
                    with zipf.open(member) as stream:
                        version=np.lib.format.read_magic(stream)
                        shape,_,dtype=np.lib.format.read_array_header_1_0(stream) if version==(1,0) else np.lib.format.read_array_header_2_0(stream)
                    if 17408 in shape[1:]:fields[key]=dict(shape=shape,dtype=str(dtype))
            if not fields:continue
            with np.load(f,allow_pickle=False) as z:
                ids=z['ids'].tolist() if 'ids' in z.files else []
            matched=sorted({intersect[c] for c in ids if c in intersect})
            entry=dict(run=receipt['run_id'],file=f.name,fields=fields,exact_prompt_cases_in_run=len(intersect),exact_field_rows=matched)
            findings.append(entry)
            if matched:hits.append(entry)
    save(OUT/'inventory.json',dict(required=len(need),full_width_candidates=findings,overlaps=hits,
        excluded='Scores in the control source are gradient-times-activation, without the separate activation; pooled rankings and wrong-position fields do not substitute.'))
    if hits:raise ValueError('An exact full-width field already exists; inspect and reuse it before acquisition.')


def launch():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json')
    assert not (OUT/'run-location.json').exists() and proof['matches'][METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    rows=forecast_rows()
    need={r['case_id'] for r in rows}|{cid for r in rows for cid in r['training_ids']}
    inventory(need)
    original=prior.lines(FIXED/'questions.jsonl');qs=[q for q in original if q['case_id'] in need]
    assert len(qs)==len(need)
    packets=[]
    for split in ('train','validation','test'):
        subset=[r for r in original if r['split']==split]
        for first in range(0,len(subset),12):
            ids=[r['case_id'] for r in subset[first:first+12]]
            if need.intersection(ids):packets.append(ids)
    assert set(need)=={c for ids in packets for c in ids if c in need}
    write_questions(OUT/'questions.jsonl',qs)
    plan=read(FIXED/'protocol.json');acq=plan['acquisition']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    pplan=read(PARENT/'protocol.json')['analysis']['selection']
    deps=(SCRIPT,VIEW,QA,prior.SCRIPT,HERE/'real_object_color_native.py',HERE/'real_object_color_atlas.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py')
    assert file_sha(FIXED/'test.py')==file_sha(HERE/'real_object_color_native.py')
    spec=dict(rules=RULE,parents=proof['parents'],inventory=file_sha(OUT/'inventory.json'),packets=packets,
        limits=LIMIT,seed=SEED,groups=GROUPS,units=pplan['units'],choices=pplan['choices'],colors=pplan['colors'],
        dependencies={p.name:file_sha(p) for p in deps})
    code=file_sha(SCRIPT);sha=file_sha(OUT/'questions.jsonl')
    plan.update(title='同层等频等幅单元能否复现无档案十二单元的选色预测',objective=RULE['question'],principle=RULE['prediction'],
        hypothesis='The fixed B36/B39 group predicts emitted colour more accurately than matched same-layer unit sets in the same cross-parent splits.',
        criteria=RULE['matching']+' '+RULE['prediction'],alternatives='Typical MLP activation patterns or lexical/category readout may explain comparable gains.',
        entrypoint_sha256=code,execution_args=['worker'],dataset=plan['dataset']|dict(id='native-matched-hue-readout',revision='v1',
            case_count=len(qs),questions_file_sha256=sha,content_sha256=sha,exposure=RULE['material'],split_manifest_sha256=digest([r['training_ids'] for r in rows])),
        acquisition=acq|dict(inputs_sha256=digest([r['input_ids'] for r in qs]),entrypoint_sha256=code,code_sha256=code,
            questions_file_sha256=sha,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['worker'],width=64,batch=12,greedy_steps=1),
            capture=dict(layers=[36,39],readouts=['last prompt token'],boundary='Native BF16 full post-SwiGLU pre-down activation; exact original word, grouped logits and original G/U/A as calibration.')),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.,
        archive_decision='new_acquisition',archive_reason='同题同布局既有归档只存指定单元或归因；只补两层缺少的答前全宽 A，复用原始训练与评估名册。',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def capture(work,qs,spec,stage):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    from real_object_color_native import setup
    from real_object_color_atlas import logits_info
    print(f'{stage}: loading CUDA BF16; cap {LIMIT[stage]} seconds.',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    need={q['case_id'] for q in qs};allq={q['case_id']:q for q in prior.lines(FIXED/'questions.jsonl')}
    cases={r['case_id']:r for r in prior.lines(PARENT/'case_results.jsonl')}
    refs={r['case_id']:r for r in prior.lines(PARENT/'native.jsonl')}
    groups=spec['packets'][:1] if stage=='technical' else spec['packets'][1:]
    ids=[c for group in groups for c in group if c in need]
    fields={b:np.empty((len(ids),17408),dtype=np.uint16) for b in (36,39)}
    index={cid:i for i,cid in enumerate(ids)};audit={c:{} for c in ids};start=monotonic()
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            batches=[setup(m,[allq[c] for c in group]) for group in groups]
            for b in range(40):
                with m.block(b) as layer:
                    for c in batches:
                        valid=c['valid'];mask=valid[:,None,None,:]&t.ones(64,64,dtype=t.bool,device='cuda').tril()
                        pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                        x=c['x']['native'].cuda();q,k,v=m.qkv(layer,x,m.rope(x,pos))
                        z=m.attention(layer,q,k,v,mask).reshape_as(x);p=x+layer.self_attn.o_proj(z)
                        h=layer.post_attention_layernorm(p);g=layer.mlp.gate_proj(h);u=layer.mlp.up_proj(h);a=layer.mlp.act_fn(g)*u
                        if b in fields:
                            us=spec['units'][str(b)]
                            gua=t.stack([v[:len(c['qs']),-1,us] for v in (g,u,a)],-1).float().cpu().numpy()
                            full=a[:len(c['qs']),-1].contiguous().view(t.uint16).cpu().numpy()
                            for i,row in enumerate(c['qs']):
                                cid=row['case_id']
                                if cid not in index:continue
                                fields[b][index[cid]]=full[i];key='gua'+str(b)
                                audit[cid][key]=np.array_equal(gua[i],np.array(refs[cid][key],dtype=np.float32))
                        c['x']['native']=(p+layer.mlp.down_proj(a)).cpu()
                if b==0 or (b+1)%5==0:progress(f'{stage}, {len(ids)} required rows',b+1,40,start,m)
                if b in fields:np.savez_compressed(work/f'{stage}-B{b}.npz',ids=ids,A_bf16=fields[b])
            for c in batches:
                logits=m.logits(c['x']['native'][:,-1].cuda());tops=logits.argmax(-1).cpu().tolist()
                scores=logits_info(logits,spec['choices']).cpu().tolist()
                for j,q in enumerate(c['qs']):
                    cid=q['case_id']
                    if cid not in audit:continue
                    native=cases[cid]['outputs']['native']
                    audit[cid].update(top=tops[j]==native['id'],scores=scores[j]==native['scores'],measured_top=tops[j],measured_scores=scores[j])
        finally:m.close()
    ok=all(all(v.get(k) is True for k in ('gua36','gua39','top','scores')) for v in audit.values())
    save(work/f'{stage}-audit.json',dict(passed=ok,rows=audit))
    print(f'{stage}: {len(ids)} rows; original identity passed={ok}',flush=True)


def read_fields(work):
    banks={};order=None
    for layer in ('36','39'):
        ids=[];arrays=[]
        for stage in LIMIT:
            with np.load(work/f'{stage}-B{layer}.npz',allow_pickle=False) as data:
                ids.extend(data['ids'].tolist())
                arrays.append((data['A_bf16'].astype(np.uint32)<<16).view(np.float32))
        assert len(ids)==len(set(ids)) and (order is None or ids==order)
        order=ids;banks[layer]=np.concatenate(arrays)
        assert banks[layer].shape==(len(ids),17408) and np.isfinite(banks[layer]).all()
    return {cid:i for i,cid in enumerate(order)},banks


def assignment(pools,rng):
    choices=[rng.permutation(p).tolist() for p in pools]
    owners={}
    def reserve(i,visited):
        for unit in choices[i]:
            if unit in visited:continue
            visited.add(unit)
            if unit not in owners or reserve(owners[unit],visited):
                owners[unit]=i
                return True
        return False
    for i in sorted(range(len(pools)),key=lambda i:len(pools[i])):
        if not reserve(i,set()):return None
    return [u for u,i in sorted(owners.items(),key=lambda kv:kv[1])]


def match(train_ids,index,banks,spec):
    strata={};panels=[];key=digest(train_ids)
    for layer,bank in banks.items():
        x=bank[[index[c] for c in train_ids]].astype(np.float64)
        freq=(np.abs(x)>=1).mean(0);rms=np.sqrt(np.mean(x*x,axis=0))
        fixed=spec['units'][layer];allowed=np.ones(len(freq),dtype=bool);allowed[fixed]=False
        strata[layer]=[]
        for u in fixed:
            eligible=allowed&(np.abs(freq-freq[u])<=0.1)&(rms>=0.8*rms[u])&(rms<=1.2*rms[u])
            strata[layer].append(dict(unit=u,rms=float(rms[u]),frequency=float(freq[u]),pool=np.flatnonzero(eligible).tolist()))
    minimum=min(len(s['pool']) for layer in strata.values() for s in layer)
    if minimum:
        for p in range(GROUPS):
            selection={}
            for layer,slots in strata.items():
                rng=np.random.default_rng(int(digest([SEED,key,p,layer])[:16],16))
                sel=assignment([s['pool'] for s in slots],rng)
                if sel is None:break
                selection[layer]=sel
            if len(selection)!=2:break
            panels.append(selection)
    assert len(panels) in (0,GROUPS)
    return dict(training_ids=list(train_ids),status='unmatched' if not panels else 'full' if minimum>=16 else 'limited',
                minimum=minimum,strata=strata,panels=panels,unique=len({digest(p) for p in panels}))


def predict(features,ntrain,labels,classes):
    train=features[:ntrain];mean=train.mean(0);sd=train.std(0);sd[sd<1e-9]=1.
    train=(train-mean)/sd;x=(features[ntrain:]-mean)/sd
    p=labels.mean(0);w=np.linalg.solve(train.T@train+np.eye(train.shape[1]),train.T@(labels-p))
    scores=p+x@w;scores[:,p==0]=-np.inf
    return [classes[j] for j in scores.argmax(axis=1)]


def metrics(rows):
    if not rows:return None
    labels=sorted({r['actual'] for r in rows});actual=np.array([r['actual'] for r in rows])
    def measure(guesses):
        ok=np.array(guesses)==actual
        by={s:[int(ok[actual==s].sum()),int((actual==s).sum())] for s in labels}
        return dict(correct=int(ok.sum()),micro=float(ok.mean()),balanced=float(np.mean([a/b for a,b in by.values()])),per_class=by)
    baseline=measure([r['predictions']['baseline'] for r in rows]);fixed=measure([r['predictions']['joint'] for r in rows])
    control=[measure([r['matched_predictions'][i] for r in rows]) for i in range(GROUPS)]
    def dist(v):
        return dict(median=float(np.median(v)),p95=float(sorted(v)[int(np.ceil(.95*len(v)))-1]),min=float(min(v)),max=float(max(v)))
    return dict(n=len(rows),families=len({r['family_id'] for r in rows}),baseline=baseline,fixed=fixed,
                control={k:dist([v[k] for v in control]) for k in ('correct','micro','balanced')},
                control_class_correct={s:dist([v['per_class'][s][0] for v in control]) for s in labels},
                controls_at_least_fixed=sum(v['correct']>=fixed['correct'] for v in control))


def analyze(work,qs,spec):
    index,banks=read_fields(work)
    assert set(index)=={q['case_id'] for q in qs}
    cases={q['case_id']:q for q in prior.lines(PARENT/'case_results.jsonl')}
    all_forecasts=prior.lines(PARENT/'forecasts.jsonl');forecasts=[r for r in all_forecasts if 'predictions' in r]
    groups=defaultdict(list)
    for r in forecasts:groups[(r['task'],tuple(r['training_ids']))].append(r)
    matches={};view=[];checked=0
    prompts={q['case_id']:q for q in qs}
    for (task,train_ids),rows in groups.items():
        key=digest(train_ids)
        if key not in matches:matches[key]=match(train_ids,index,banks,spec)
        strata=matches[key];ids=list(train_ids)+[r['case_id'] for r in rows];offset=len(train_ids)
        examples=[cases[c] for c in ids];cats=sorted({r['category'] for r in examples[:offset]})
        base=np.array([[r['n_tokens']]+[int(r['category']==c) for c in cats] for r in examples],dtype=float)
        classes=spec['colors'] if task=='hue' else ['colour','punctuation']
        targets=[r['outputs']['native']['hue'] if task=='hue' else ('colour' if r['outputs']['native']['hue'] else 'punctuation') for r in examples[:offset]]
        labels=np.array([[s==c for c in classes] for s in targets],dtype=float)
        act={k:v[[index[c] for c in ids]] for k,v in banks.items()}
        def columns(units):return [act[k][:,units[k]] for k in ('36','39')]
        a,b=columns(spec['units'])
        for method,features in zip(prior.MODELS,[base,np.c_[base,a],np.c_[base,b],np.c_[base,a,b]]):
            predicted=predict(features,offset,labels,classes)
            for i,r in enumerate(rows):
                if predicted[i]!=r['predictions'][method]:raise ValueError(f"Prior forecast mismatch: {r['case_id']} {task} {method}")
                checked+=1
        random_predictions=[]
        for panel in strata['panels']:
            a,b=columns(panel)
            random_predictions.append(predict(np.c_[base,a,b],offset,labels,classes))
        for i,r in enumerate(rows):
            r.update(roster=key,status=strata['status'],matched_predictions=[p[i] for p in random_predictions])
            j=index[r['case_id']];q=prompts[r['case_id']]
            raw=lambda units:{k:v[j,units[k]].tolist() for k,v in banks.items()}
            view.append(dict(case_id=r['case_id'],prompt=q['prompt'],position=len(q['input_ids'])-1,token_id=q['input_ids'][-1],
                             noun=r['noun'],task=task,frame=r['frame'],split=r['split'],actual=r['actual'],prediction=r['predictions']['joint'],
                             roster=key,status=r['status'],fixed=raw(spec['units']),controls=[raw(p) for p in strata['panels']],guesses=r['matched_predictions']))
    # Return to the archived question order for every comparison and for the UI.
    sort_key={(r['task'],r['case_id']):i for i,r in enumerate(forecasts)}
    view.sort(key=lambda r:sort_key[(r['task'],r['case_id'])])
    write_questions(work/'case_results.jsonl',all_forecasts);save(work/'matching.json',matches)
    display=dict(rows=view,units=spec['units'],panels={k:v['panels'] for k,v in matches.items()});save(work/'selected-raw.json',display)
    summary={}
    for task in ('hue','format'):
        rows=[r for r in forecasts if r['task']==task]
        scopes={}
        for scope in ('full','limited','available'):
            subset=[r for r in rows if r['status']==scope or (scope=='available' and r['matched_predictions'])]
            scopes[scope]=dict(pooled=metrics(subset),by_split_frame={f'{s}-{f}':metrics([r for r in subset if r['split']==s and r['frame']==f])
                for s in ('validation','test') for f in (0,1)})
        summary[task]=dict(eligible=len(rows),status=dict(Counter(r['status'] for r in rows)),comparison=scopes,
            missing=dict(Counter(r['missing'] for r in all_forecasts if r['task']==task and 'missing' in r)))
    full=summary['hue']['comparison']['full'];pool=full['pooled']
    nominated=bool(pool and pool['n']==summary['hue']['eligible'] and all(pool['fixed'][m]>pool['control'][m]['p95'] for m in ('micro','balanced'))
                   and all(d and d['fixed']['correct']>d['control']['correct']['median'] for d in full['by_split_frame'].values()))
    lib=REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (work/'matched-3d.html').write_text(html.replace('__DATA__',json.dumps(display,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    return dict(measured=len(index),forecasts=len(forecasts),prior_predictions_reproduced=checked,rosters=len(matches),summary=summary,
                nominated=nominated,open_material_only=True,causal_intervention=False)


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=prior.lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    for path in (SCRIPT,VIEW,QA,prior.SCRIPT,HERE/'real_object_color_native.py',HERE/'real_object_color_atlas.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py'):
        assert file_sha(path)==spec['dependencies'][path.name]
    if sys.argv[1] in LIMIT:return capture(work,qs,spec,sys.argv[1])
    registered={};report={'stages':{}}
    def keep(name,role):
        registered[name]=role
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in registered.items()]))
    for path in (OUT/'centre-search.json',OUT/'inventory.json',VIEW,QA):
        shutil.copyfile(path,work/path.name);keep(path.name,'reproducibility')
    try:
        for stage,limit in LIMIT.items():
            checked_dir(work,600*2**20,operation='固定色词读出 '+stage)
            print(f'{stage} 0/40; wall cap {limit} seconds',flush=True);start=monotonic()
            try:subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,stage],timeout=limit,check=True)
            finally:
                for f in work.glob(stage+'-*'):keep(f.name,'native_field' if f.suffix=='.npz' else 'reproducibility')
            audit=read(work/f'{stage}-audit.json')
            report['stages'][stage]=dict(passed=audit['passed'],rows=len(audit['rows']),wall_seconds=round(monotonic()-start,2))
            if not audit['passed']:
                report.update(stopped=stage,reason='original top ID, scores or twelve native G/U/A changed')
                write_questions(work/'case_results.jsonl',[dict(case_id=k,stage=stage,**v) for k,v in audit['rows'].items()])
                save(work/'conclusion.json',report);return
        with threadpool_limits(limits=1):report.update(analyze(work,qs,spec))
        for name,role in [('matching.json','reproducibility'),('selected-raw.json','derived'),('matched-3d.html','derived')]:keep(name,role)
        save(work/'conclusion.json',report)
        subprocess.run(['node',str(QA),str(work)],check=True,timeout=100);keep('browser-check.json','reproducibility')
    except Exception as e:
        report['failure']=dict(kind=type(e).__name__,detail=str(e));save(work/'conclusion.json',report)
        if not (work/'case_results.jsonl').exists():write_questions(work/'case_results.jsonl',[report['failure']])
        raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json')
    assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center);readback(center,OUT,loc['run_id'],receipt)
    for name in ('conclusion.json','case_results.jsonl','matching.json','selected-raw.json','browser-check.json','matched-3d.html','server-receipt.json'):
        path=(record if name=='server-receipt.json' else work)/name
        if path.exists() and not (OUT/name).exists():os.link(path,OUT/name)
    print('Verified private readback',len(receipt['artifacts']),loc['run_id'],flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker',*LIMIT):worker()
    else:
        checked_dir(OUT,1<<30,operation='固定布局同层单元匹配')
        sys.exit({'search':search,'launch':launch,'readback':read_back}[sys.argv[1]]())
