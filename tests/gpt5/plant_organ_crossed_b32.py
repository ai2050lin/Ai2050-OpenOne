"""Fixed B32--34 readout in previously untested flower/fruit genera, crossed names and frames."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

import plant_organ_colour_layers as layers
import plant_organ_crossed_sources as materials
import object_color_source_transfer as generation
from plant_alias_organ import norm, order, sim
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,assert_closed,bounded_engine,
    checked_dir,digest,file_sha,GpuLease,read,readback,save,snapshot,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=materials.OUT
SCRIPT=layers.HERE/'plant_organ_crossed_b32.py'
REPLAY=layers.HERE/'plant_organ_crossed_replay.html'
BLOCKS=(32,33,34)
BUDGET=720
CAP=12
RULES=dict(target='Native centered eleven-colour logit difference, fruit minus flower. Test the fixed answer position at each of B32,B33,B34. A single shared slope and per-colour intercept are trained only on the original 22 discovery genera common-name frame 0. No fitting and no layer selection on new species.',
    prediction='Each of 12 cells (four name x wording panels, three blocks) requires >=10% reduction in genus-mean MAE vs old training mean and paired exact one-sided genus sign p times 12 <=.05 (exclude exact ties). All twelve required. Report strongest colour increase and whole-vocabulary choice change separately.',
    behavior='Unrestricted greedy generation until EOS or 12 steps. Each name x frame x organ requires >=90% exact basic-color answer format and >=75% in the botanical reference. Each name x frame requires both organs correct in >=60% of genera and strictly more jointly correct than both frozen training-organ modal and lexical trigram neighbour predictors. Gray/grey equivalent. No filtering to correct answers for any prediction.',
    technical='All one-token edits length- and prefix-matched, every before-organ residual bit-identical across organs at all 41 boundaries. Reproduce 8 archived anchor first IDs exactly and eleven centered scores with max error <=0.51. Decode new terminal residual on CPU: max error <=0.51 vs measured scores and >=98% within-eleven winner agreement. Any technical failure invalidates the assessment.',
    inference='New genera relative to the flower-fruit source designs, not a test of pretraining novelty. Four conditions share taxa. Failure of biological accuracy precludes promotion to a colour-memory circuit. No edits or causal claims in this test.')


def workloads():
    loc=read(layers.OUT/'run-location.json')
    record=Path(loc['record'])
    return loc['run_id'],record,Path(read(record/'review.json')['scratch'])


def design():
    checked_dir(OUT,2**30,operation='新属花果交叉确认')
    mat=read(OUT/'material.json')
    if not mat['material_gate']:
        raise ValueError('Need at least 22 eligible new genera')
    oldid,record,work=workloads()
    live=Client(CENTER,token_file=TOKEN_FILE).request('/runs/'+oldid+'/receipt?verify=true')
    hashes={r['name']:r['sha256'] for r in live['artifacts']}
    required=('layer-colour-readouts.npz','questions.jsonl','protocol.json','case_results.jsonl')
    if live['receipt_sha256']!=read(OUT/'source-freeze.json')['parent'] or not live['readback_verified'] or any(file_sha(work/n)!=hashes[n] for n in required):
        raise ValueError('Frozen training source mismatch')
    original=lines(work/'questions.jsonl')
    acq=read(record/'protocol.json')['acquisition']
    if snapshot(MDL)!=acq['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=acq['tokenizer_sha256']:
        raise ValueError('Model or tokenizer changed')
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    templates={q['frame']:q for q in original if q['part']=='flower'}
    training=[q for q in original if q['mode']=='common' and q['cohort']=='discovery']
    with np.load(work/'layer-colour-readouts.npz',allow_pickle=False) as f:
        ids=f['ids'].tolist()
        if ids!=[q['case_id'] for q in original]:
            raise ValueError('Misaligned training targets')
        ix={(q['family_id'],q['part']):ids.index(q['case_id']) for q in training}
        pairs=np.array([[ix[g,p] for p in ('flower','fruit')] for g in sorted({k[0] for k in ix})])
        if pairs.shape!=(22,2):
            raise ValueError('Training sample changed')
        y=f['original'][pairs[:,1]]-f['original'][pairs[:,0]]
        x=f['scores'][pairs[:,1]]-f['scores'][pairs[:,0]]
    mu=y.mean(0)
    pred={}
    for b in BLOCKS:
        feature=x[:,b+1,2]
        centered=feature-feature.mean(0)
        slope=float((centered*(y-mu)).sum()/(centered**2).sum())
        pred[str(b)]=dict(slope=slope,xmean=feature.mean(0).tolist())
    save(OUT/'predictor.json',dict(target_mean=mu.tolist(),blocks=pred,training_ids=[q['case_id'] for q in training],
        parent=live['receipt_sha256'],source_hashes={n:hashes[n] for n in required}))
    cases=[]
    previous=set(read(OUT/'source-freeze.json')['exclude_genera'])
    for r in mat['roster']:
        if r['genus'] in previous:
            raise ValueError('Previously exposed flower/fruit genus')
        for mode,name in [('common',r['alias']),('latin',r['taxon'])]:
            for frame,base in sorted(templates.items()):
                arms=[]
                for part in ('flower','fruit'):
                    oldname='Plant: '+base['display']+'.'
                    if base['actual_input'].count(oldname)!=1 or base['actual_input'].count('Organ: flower.')!=1:
                        raise ValueError('Unrecognized original prompt')
                    def substitute(s):
                        return s.replace(oldname,'Plant: '+name+'.').replace('Organ: flower.','Organ: '+part+'.')
                    prompt=substitute(base['prompt'])
                    chat=substitute(base['actual_input'])
                    assert base['input_ids']==tok.encode(base['actual_input'],add_special_tokens=False).ids
                    token_ids=tok.encode(chat,add_special_tokens=False).ids
                    arms.append(dict(case_id=f"{r['genus']}/{mode}/{frame}/{part}",family_id=r['genus'],cohort='new',
                        alias=r['alias'],noun=r['taxon'],display=name,mode=mode,frame=frame,part=part,answers=r['colors'][part],
                        prompt=prompt,actual_input=chat,input_ids=token_ids,source=r['url'],gbif=r['gbif']))
                a,b=(z['input_ids'] for z in arms)
                diff=[i for i,(s,t) in enumerate(zip(a,b)) if s!=t]
                if len(a)!=len(b) or len(diff)!=1 or not 0<diff[0]<len(a)-1 or len(a)+CAP>208:
                    raise ValueError('Invalid paired prompts')
                for z in arms:
                    if tok.decode([z['input_ids'][diff[0]]]).strip()!=z['part']:
                        raise ValueError('Unexpected differing token')
                    z['sites']=[diff[0]-1,diff[0],len(a)-1]
                cases.extend(arms)
    anchors=[dict(q,cohort='anchor') for q in original[:8]]
    cases=anchors+cases
    if len({q['case_id'] for q in cases})!=len(cases) or len(cases)!=8+8*len(mat['roster']):
        raise ValueError('Unbalanced test panel')
    write_questions(OUT/'questions.jsonl',cases)
    qsha=file_sha(OUT/'questions.jsonl')
    old=read(record/'protocol.json')
    deps=[SCRIPT,REPLAY,Path(materials.__file__),Path(materials.source.__file__),Path(generation.__file__),
          layers.SCRIPT,layers.local.SCRIPT,layers.HERE/'c022_bounded_bf16_reader.py',layers.HERE.parent/'glm5/kv_bf_q14.py']
    policy=dict(rules=RULES,blocks=BLOCKS,budget_seconds=BUDGET,choices=old['analysis']['selection']['choices'],
        hashes={n:file_sha(OUT/n) for n in ('predictor.json','source-freeze.json','material.json')},
        source_files={p.name:file_sha(p) for p in sorted((OUT/'source').glob('*.json'))},
        dependencies={p.name:file_sha(p) for p in deps},parent=live['receipt_sha256'])
    plan=old|dict(title='固定答前 B32–B34 在新植物属上的花果预测，名称与句式正交交叉',objective=RULES['target'],
        hypothesis='The fixed window transfers across all four name/frame combinations beyond the generic organ prior.',
        criteria=RULES['technical']+' '+RULES['prediction']+' '+RULES['behavior'],principle=RULES['target'],alternatives=RULES['inference'],
        dataset=old['dataset']|dict(id='plant-new-genera-crossed-organ-b32',case_count=len(cases),questions_file_sha256=qsha,
            content_sha256=qsha,split_manifest_sha256=digest([q['case_id'] for q in cases]),exposure=RULES['inference']),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in cases]),questions_file_sha256=qsha,
            entrypoint_sha256=file_sha(SCRIPT),code_sha256=digest(policy['dependencies']),environment_sha256=digest(layers.runtime_identity()),
            generation=dict(script_args=['worker'],batch=8,width=208,greedy_steps=CAP)),
        entrypoint_sha256=file_sha(SCRIPT),execution_args=['worker'],
        analysis=dict(method_version=materials.METHOD,selection=policy,scoring_sha256=digest(policy),code_sha256=file_sha(SCRIPT),
            required_artifact_roles=['native_field','results','case_results','questions','reproducibility','log']))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    return plan,oldid


def launch():
    center=Center(CENTER,TOKEN_FILE)
    client=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if client.request('/runs?method='+materials.METHOD+'&limit=1')['total']:
        raise ValueError('Run already exists')
    plan,origin=design()
    acq=plan['acquisition']
    save(OUT/'preflight.json',client.preflight(plan))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.,
        archive_decision='new_acquisition',archive_reason='New complete factorial on independent flower/fruit genera. Eight previously open prompts are technical anchors only.',
        archive_source_run_id=origin,center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],
        tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return layers.routine(args,suite='gpt5',archive_client=client,on_registered=registered)


def finish_answers(rows,clean):
    import torch
    from kv_bf_q14 import Engine
    with GpuLease(),torch.inference_mode():
        m=bounded_engine(Engine)()
        try:
            eos=m.model.generation_config.eos_token_id
            stop={eos} if isinstance(eos,int) else set(eos)
            seq={q['case_id']:[a[0]] for q,a in zip(rows,clean)}
            for _ in range(1,CAP):
                active=[q for q in rows if seq[q['case_id']][-1] not in stop]
                if not active:
                    break
                for chunk in generation.forward(m,active,seq,False):
                    tokens=m.logits(chunk['y'].cuda()).argmax(-1).tolist()
                    for q,t in zip(chunk['rows'],tokens):
                        seq[q['case_id']].append(t)
            result=[]
            for q,(first,scores) in zip(rows,clean):
                ids=seq[q['case_id']]
                ended=ids[-1] in stop
                output=m.tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)
                word='gray' if output=='grey' else output
                result.append(dict(case_id=q['case_id'],genus=q['family_id'],mode=q['mode'],frame=q['frame'],part=q['part'],
                    first=first,scores=scores,generated=ids,eos=ended,output=output,answers=q['answers'],
                    valid=ended and word in layers.COLORS,correct=ended and word in q['answers']))
            return result
        finally:
            m.close()


def analyze(work,qs,res,policy):
    fit=read(work/'predictor.json')
    prior=np.array(fit['target_mean'])
    tokids=sorted(set(sum(policy['choices'],[])))
    w=layers.local.matrix('lm_head.weight',tokids)*layers.local.matrix('model.norm.weight')
    groups=[[tokids.index(v) for v in group] for group in policy['choices']]
    eps=read(MDL/'config.json')['rms_norm_eps']
    fields=[]
    prefixes={}
    import hashlib
    for off in range(0,len(qs),8):
        with np.load(work/f'fields-{off//8:02}.npz',allow_pickle=False) as f:
            qbatch=qs[off:off+8]
            if f['case_ids'].tolist()!=[q['case_id'] for q in qbatch] or f['sites'].tolist()!=[q['sites'] for q in qbatch]:
                raise ValueError('Native field case misalignment')
            bits=f['hs']
            if bits.shape!=(8,41,3,5120):
                raise ValueError('Unexpected native geometry')
            for j,q in enumerate(qbatch):
                prefixes[q['case_id']]=hashlib.sha256(bits[j,:,0].tobytes()).hexdigest()
            h=layers.local.unpack(bits[:,:,2])  # actual final prompt position at every layer
            z=(h@w.T)/np.sqrt((h*h).mean(-1,keepdims=True)+eps)
            color=np.stack([logsumexp(z[...,g],axis=-1) for g in groups],axis=-1)
            fields.extend(color-color.mean(-1,keepdims=True))
    x=np.stack(fields)
    y=np.array([r['scores'] for r in res])
    y-=y.mean(-1,keepdims=True)
    _,_,oldwork=workloads()
    old={q['case_id']:q for q in lines(oldwork/'case_results.jsonl')}
    train=[q for q in lines(oldwork/'questions.jsonl') if q['cohort']=='discovery' and q['mode']=='common']
    truth=np.array([old[q['case_id']]['scores'] for q in qs[:8]])
    truth-=truth.mean(-1,keepdims=True)
    anchors=sum(res[i]['first']==old[q['case_id']]['top'] for i,q in enumerate(qs[:8]))
    new_error=float(np.abs(x[8:,-1]-y[8:]).max())
    winner=float((x[8:,-1].argmax(1)==y[8:].argmax(1)).mean())
    equality=0
    genera=sorted({q['family_id'] for q in qs[8:]})
    lookup={(q['family_id'],q['mode'],q['frame'],q['part']):i for i,q in enumerate(qs) if q['cohort']=='new'}
    pairs=[]
    scores={}
    behavior={}
    for mode in ('common','latin'):
        for frame in (0,1):
            cells=[]
            for genus in genera:
                ia,ib=(lookup[genus,mode,frame,p] for p in ('flower','fruit'))
                a,b=qs[ia],qs[ib]
                equality+=prefixes[a['case_id']]==prefixes[b['case_id']]
                dx=x[ib]-x[ia]
                actual=y[ib]-y[ia]
                preds={k:(prior+d['slope']*(dx[int(k)+1]-d['xmean'])).tolist() for k,d in fit['blocks'].items()}
                ref={}
                for q in (a,b):
                    donors=[z for z in train if z['part']==q['part']]
                    votes=Counter(v for z in donors for v in z['answers'])
                    modal=min(votes,key=lambda v:(-votes[v],v))
                    name='alias' if mode=='common' else 'noun'
                    similarities=[sim(q[name],z[name]) for z in donors]
                    matches=[z for z,t in zip(donors,similarities) if t==max(similarities)]
                    nearest=min(matches,key=lambda z:order(z['noun']))
                    lexical=min(nearest['answers'],key=lambda v:(-votes[v],v)) if max(similarities)>0 else modal
                    ref[q['part']]=dict(modal=modal,lexical=lexical)
                rows=[res[j] for j in (ia,ib)]
                pair=dict(genus=genus,noun=a['noun'],alias=a['alias'],mode=mode,frame=frame,ids=[a['case_id'],b['case_id']],
                    output=[r['output'] for r in rows],correct=[r['correct'] for r in rows],valid=[r['valid'] for r in rows],
                    first_changed=rows[0]['first']!=rows[1]['first'],refs=[q['answers'] for q in (a,b)],baseline_answers=ref,
                    actual=actual.tolist(),predictions=preds,baseline_error=float(np.abs(actual-prior).mean()),
                    errors={k:float(np.abs(actual-v).mean()) for k,v in preds.items()})
                pairs.append(pair)
                cells.append(pair)
            name=f'{mode}-{frame}'
            scores[name]={}
            for k in fit['blocks']:
                gains=np.array([p['baseline_error']-p['errors'][k] for p in cells])
                wins=int((gains>0).sum())
                nonzero=int(np.count_nonzero(gains))
                pval=min(1.,12*binomtest(wins,nonzero,.5,alternative='greater').pvalue) if nonzero else 1.
                base=float(np.mean([p['baseline_error'] for p in cells]))
                mae=float(np.mean([p['errors'][k] for p in cells]))
                scores[name][k]=dict(n=len(cells),wins=wins,baseline=base,mae=mae,reduction=1-mae/base,adjusted_p=pval,
                    top_gain_correct=sum(int(np.argmax(p['actual'])==np.argmax(p['predictions'][k])) for p in cells),
                    passed=bool(mae<=.9*base and pval<=.05))
            flags=np.array([p['correct'] for p in cells])
            valid=np.array([p['valid'] for p in cells])
            both=int(flags.all(1).sum())
            baselines={key:sum(all(p['baseline_answers'][part][key] in p['refs'][idx] for idx,part in enumerate(('flower','fruit'))) for p in cells)
                       for key in ('modal','lexical')}
            behavior[name]=dict(n=len(cells),correct=flags.sum(0).tolist(),format=valid.sum(0).tolist(),both=both,
                baselines=baselines,first_changed=sum(p['first_changed'] for p in cells),passed=bool((flags.mean(0)>=.75).all()
                and (valid.mean(0)>=.90).all() and both>=.60*len(cells) and both>max(baselines.values())))
    tech=dict(anchor_first=anchors,anchor_score_error=float(np.abs(y[:8]-truth).max()),prefix_identical=equality,
        pairs=len(pairs),terminal_error=new_error,terminal_winner=winner)
    tech['passed']=bool(anchors==8 and tech['anchor_score_error']<=.51 and equality==len(pairs) and new_error<=.51 and winner>=.98)
    write_questions(work/'pair-predictions.jsonl',pairs)
    np.savez_compressed(work/'answer-readouts.npz',ids=[q['case_id'] for q in qs],scores=x,native=y)
    build_replay(work,pairs,qs,x)
    return dict(genera=len(genera),new_questions=len(qs)-8,technical=tech,panels=scores,behavior=behavior,
        prediction_gate=tech['passed'] and all(c['passed'] for p in scores.values() for c in p.values()),
        behavior_gate=tech['passed'] and all(c['passed'] for c in behavior.values()))


def build_replay(work,pairs,qs,x):
    idx={q['case_id']:i for i,q in enumerate(qs)}
    data=[]
    for pair in pairs:
        a,b=(idx[k] for k in pair['ids'])
        show=dict(pair,trace=(x[b]-x[a]).tolist(),sources=[qs[a]['source'],qs[a]['gbif']],
            prompts=[qs[j]['prompt'] for j in (a,b)],sites=[qs[j]['sites'] for j in (a,b)])
        data.append(show)
    lib=layers.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=REPLAY.read_text(encoding='utf8').replace('/*PLOTLY*/',lib.read_text(encoding='utf8')).replace('__PLOT_LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    html=html.replace('__PAYLOAD__',json.dumps(dict(colors=layers.COLORS,rows=data),ensure_ascii=False).replace('</','<\\/'))
    (work/'flower-fruit-3d.html').write_text(html,encoding='utf8')


def run():
    start=monotonic()
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json')
    policy=plan['analysis']['selection']
    qs=lines(qp)
    if file_sha(Path(__file__))!=plan['entrypoint_sha256'] or file_sha(qp)!=plan['dataset']['questions_file_sha256']:
        raise ValueError('Run differs from registration')
    deps=policy['dependencies']
    if any(file_sha(next(p for p in (layers.HERE/name,layers.HERE.parent/'glm5'/name) if p.exists()))!=h for name,h in deps.items()):
        raise ValueError('Frozen dependency mismatch')
    files=[]
    def manifest(name,role):
        files.append(dict(path=name,role=role,retention='important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=files))
    for n,h in policy['hashes'].items():
        if file_sha(OUT/n)!=h:
            raise ValueError('Frozen material or predictor changed')
        shutil.copyfile(OUT/n,work/n)
        manifest(n,'reproducibility')
    with ZipFile(work/'source-facts.zip','w',ZIP_DEFLATED) as z:
        for name,h in policy['source_files'].items():
            path=OUT/'source'/name
            if file_sha(path)!=h:
                raise ValueError('Botanical source fields differ from registration')
            z.write(path,'facts/'+path.name)
        for name in deps:
            z.write(next(p for p in (layers.HERE/name,layers.HERE.parent/'glm5'/name) if p.exists()),'code/'+name)
    manifest('source-facts.zip','reproducibility')
    print(f'Native BF16 started 0/40, {len(qs)} prompts; cumulative cap {BUDGET}s.',flush=True)
    clean=layers.capture(work,qs,policy['choices'],manifest,start)
    result=finish_answers(qs,clean)
    gpu_wall=monotonic()-start
    write_questions(work/'case_results.jsonl',result)
    with threadpool_limits(limits=4):
        report=analyze(work,qs,result,policy)
    for name in ('pair-predictions.jsonl','answer-readouts.npz','flower-fruit-3d.html'):
        manifest(name,'derived')
    save(work/'conclusion.json',dict(report,elapsed_seconds=monotonic()-start,through_generation_seconds=gpu_wall))
    print('All predictions and natural answers persisted.',flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='launch':
        raise SystemExit(launch())
    if action=='worker':
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=BUDGET,check=True)
    elif action=='compute':
        run()
    elif action=='readback':
        loc=read(OUT/'run-location.json')
        receipt=read(Path(loc['record'])/'server-receipt.json')
        if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
            raise ValueError('Incomplete receipt')
        readback(Center(CENTER,TOKEN_FILE),OUT,loc['run_id'],receipt)
