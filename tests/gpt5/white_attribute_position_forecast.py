"""Does an earlier attribute-site response improve future answer-state forecasts?"""

from collections import defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.stats import binomtest

from colour_designer_source_inventory import receipt_metadata
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
import white_attribute_edit_relay as edit
import white_relay_cross_source_residual as raw
from white_source_shape_field_preflight import lines


OUT = raw.OUT.parent / 'white_attribute_position_forecast_v1'
SCRIPT = Path(__file__)
METHOD = 'white-attribute-earlier-position-relay-forecast.v1'
RUN = 'white-attribute-earlier-position-relay-forecast-v1'
WINDOWS = ((4,12),(12,24),(24,32))
RULES = {
    'question':'Does the earlier query-token residual add transferable information about the later answer-position update, beyond the earlier answer state and generic noun-identity information?',
    'scope':'Identical open one-token colour/shape edits as Phase 3709. 30 fit families, only frame 0. 16 other previously exposed families in both frames. Keep the two adverse families outside inference. New CUDA use is zero.',
    'target':'For each frozen pair of residual indices k<j, target is the vector (recall minus shape at answer j) minus (recall minus shape at answer k), over all 5120 native coordinates. Also predict the original logged white-gray output margin contrast for the two prompts with the same available feature sets. Data at j or later never enter test-time input.',
    'comparison':'Mean, lexical plus token geometry and current answer edit, the latter augmented separately with noun state at k, earlier answer edit at max(0,k-4), or attribute edit at k. Center each feature in the training set and give each vector feature unit mean squared norm on training examples. Fixed additive linear kernels and ridge .25 for both targets. Preserve baseline predictions.',
    'gate':'At all six window/frame cells compare attribute add-on separately against each of the three nonconstant baselines, plus constant. A window passes on a target only if both frames lower mean per-case error by >=10% vs all baselines and all corresponding one-sided exact sign p values <=.05/48. Vector loss is root mean squared error across the native coordinates. Final logit contrast uses absolute error.',
    'limits':'A predictive signal cannot establish which head carried it. Both prompts are open and the shape responses lack independent shape truth. Compare the 48 fixed contrasts without selecting a different layer after evaluation.',
}


def prepare(client,center):
    queries = {}
    for kind,term in [('method',METHOD),('q','属性词'),('q','物名中继'),('q','答词残差')]:
        q = client.request('/runs?'+urlencode({kind:term,'limit':100}))
        queries[term] = {'total':q['total'],'ids':[r['id'] for r in q['items']]}
    if queries[METHOD]['total']:
        raise ValueError('This replay already exists')
    current = receipt_metadata(center,edit.OUT,('protocol.json','conclusion.json','questions.jsonl',edit.SCRIPT.name,raw.SCRIPT.name))
    if any(file_sha(p)!=current['files'][p.name] for p in (edit.SCRIPT,raw.SCRIPT)):
        raise ValueError('Original pair or raw replay helper changed')
    plan = read(edit.OUT/'protocol.json')
    old = plan['analysis']['selection']
    proofs = old['parents']
    for key, folder in [('native',raw.FIELD_OUT),('reused_residual',raw.BASELINE),('reused_objective',raw.STABLE)]:
        print(f'Hash check for archived source {key}.',flush=True)
        if receipt_metadata(center,folder,tuple(proofs[key]['files']))!=proofs[key]:
            raise ValueError(f'Source input changed: {key}')
    selection = dict(rules=RULES,windows=WINDOWS,split=old['split'],parents=proofs,pair_analysis=current)
    plan.update(title='属性词状态是否增加对未来答词残差的预测',objective=RULES['question'],principle=RULES['comparison'],
        hypothesis='Earlier attribute-site information improves prediction after controlling earlier answer and noun states.',
        alternatives='Common prompt edit, identity tracked at many positions, retained residuals or late nonlinear effects.',criteria=RULES['gate'])
    plan['analysis'] = dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(selection),selection=selection,
        required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    check = client.preflight(plan)
    origin = proofs['native']['run_id']
    if not any(r['run_id']==origin and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Exact acquisition key not found')
    reg = client.start(check,RUN,'analysis_only','复用白色原场，冻结早属性位对后续答前状态的前瞻预测。',origin)
    if reg['plan_sha']!=digest(plan) or reg['preflight_id']!=check['preflight_id']:
        raise ValueError('Unexpected registration')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    save(OUT/'registration.json',reg)
    save(OUT/'centre-search.json',dict(queries=queries,parents=proofs,pair_analysis=current))
    shutil.copyfile(edit.OUT/'questions.jsonl',OUT/'questions.jsonl')


def feature_blocks(panel,keys,k,j):
    d,m,lex,length,meta = edit.paired(panel,keys)
    noun = np.stack([panel[key]['recall'][1][k,0] for key in keys])
    vectors = {'embedding':lex,'geometry':length,'current_answer':d[:,k,2],
               'same_object_noun':noun,'earlier_answer':d[:,max(0,k-4),2],'attribute':d[:,k,1]}
    return vectors,np.column_stack((d[:,j,2]-d[:,k,2],m)).astype('d'),meta


def regress(train,test,truth):
    sims = {}
    for key,g in train.items():
        a = g.astype('d')
        b = test[key].astype('d')
        center = a.mean(axis=0)
        a -= center
        b -= center
        scale = max(np.square(a).sum(axis=1).mean(),1e-12)
        sims[key] = a@a.T/scale,b@a.T/scale
    center = truth.mean(axis=0)
    models = {'mean':np.broadcast_to(center,(len(test['embedding']),len(center)))}
    core = ('embedding','geometry','current_answer')
    for name,extras in [('current_answer',()),('with_noun',('same_object_noun',)),
                        ('with_earlier_answer',('earlier_answer',)),('with_attribute',('attribute',))]:
        first = sum(sims[k][0] for k in core+extras)
        other = sum(sims[k][1] for k in core+extras)
        models[name] = center+other@np.linalg.solve(first+.25*np.eye(len(truth)),truth-center)
    return models


def analyse():
    raw.OUT = OUT
    plan = read(OUT/'protocol.json')['analysis']['selection']
    fit,held = [sorted(plan['split'][k]) for k in ('fit_families','eval_families')]
    qs = {q['case_id']:q for q in lines(OUT/'questions.jsonl') if q['arm'] in ('recall','shape')}
    adverse = sorted({q['family_id'] for q in qs.values()}-set(fit)-set(held))
    if (len(fit),len(held),len(adverse),len(qs))!=(30,16,2,192):
        raise ValueError('Wrong readout panel')
    panel = raw.load_panel(qs)
    cases, windows, replay = defaultdict(dict), {}, {}
    for start,end in WINDOWS:
        name = f'{start}-{end}'
        features,y,_ = feature_blocks(panel,[(f,0) for f in fit],start,end)
        scored = {}
        for frame in (0,1):
            test,actual,meta = feature_blocks(panel,[(f,frame) for f in held+adverse],start,end)
            prediction = regress(features,test,y)
            error = {model:np.column_stack((np.sqrt(np.square(v[:,:-1]-actual[:,:-1]).mean(axis=1)),
                        np.abs(v[:,-1]-actual[:,-1]))) for model,v in prediction.items()}
            size = len(held)
            comps = {m:[] for m in ('native_vector','white_gray_output')}
            for column,target in enumerate(comps):
                top = error['with_attribute'][:size,column]
                for baseline,values in error.items():
                    if baseline=='with_attribute':
                        continue
                    judge = values[:size,column]
                    wins = int((top<judge).sum())
                    denominator = float(judge.mean())
                    gain = 1-float(top.mean())/denominator if denominator else None
                    comps[target].append(dict(baseline=baseline,baseline_error=denominator,attribute_error=float(top.mean()),
                        improvement=gain,wins=wins,p=float(binomtest(wins,size,.5,alternative='greater').pvalue)))
            scored[str(frame)] = comps
            replay[name+'_'+str(frame)+'_target'] = actual.astype('f')
            for model,values in prediction.items():
                replay[name+'_'+str(frame)+'_'+model] = values.astype('f')
            replay['cases_'+str(frame)] = np.array([m['case_id'] for m in meta])
            for i,item in enumerate(meta):
                row = cases[item['case_id']]
                row.update(item,cohort='evaluation' if i<size else 'adverse',true_output_delta=float(actual[i,-1]))
                row.setdefault('windows',{})[name] = dict(errors={k:v[i].tolist() for k,v in error.items()},
                    final_margin_predictions={k:float(v[i,-1]) for k,v in prediction.items()})
        gates={target:all(c['improvement'] is not None and c['improvement']>=.1 and c['p']<=.05/48
                    for frame in scored.values() for c in frame[target]) for target in ('native_vector','white_gray_output')}
        windows[name]=dict(frame_results=scored,gates=gates)
        print(f'Frozen transition {name} scored both open frames and retained both adverse families.',flush=True)
    np.savez_compressed(OUT/'future-answers.npz',**replay)
    write_questions(OUT/'case_results.jsonl',list(cases.values()))
    save(OUT/'conclusion.json',dict(windows=windows,fit_family_count=len(fit),test_family_count=len(held),
        position_pairs=66,causal_edges_added=0,gpu_seconds=0,vector_coordinates=5120,open_data=True))


def main():
    checked_dir(OUT,128*2**20,operation='属性词到后续答词位置的原场预测')
    client,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(client,center)
    if not (OUT/'conclusion.json').exists():
        analyse()
    files = {'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
             'conclusion.json':'results','runtime.log':'log','future-answers.npz':'evidence'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    for path in (SCRIPT,edit.SCRIPT,raw.SCRIPT):
        shutil.copyfile(path,OUT/path.name)
        files[path.name] = 'script' if path==SCRIPT else 'reproducibility'
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','三段固定层窗的未来答前更新与白灰分差复算。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
