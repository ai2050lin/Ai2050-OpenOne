"""Separate the common effect of a one-token request edit from family dependence."""

from collections import defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np

from colour_designer_source_inventory import receipt_metadata
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
import white_relay_cross_source_residual as parent
from white_source_shape_field_preflight import lines


OUT = parent.OUT.parent / 'white_attribute_edit_relay_v1'
SCRIPT = Path(__file__)
METHOD = 'white-attribute-edit-relay.v1'
RUN = 'white-attribute-edit-relay-v1'
SEED = 370801
PROBES = (28,32,40)
RULES = {
    'question': 'Where does a one-token color/shape edit show a reproducible noun-dependent component? Geometry and output prediction are tested separately.',
    'data': 'Same opened BF16 native panel as Phase 3706. Fit 30 families, frame 0 only. Test 16 separate but previously exposed families in both frames. Retain the two behavior counterexample families. Both prompts strictly identical except at the annotated attribute token. Require noun prefix and native noun residual equal, and answer embedding exactly equal.',
    'geometry': 'Keep native BF16 converted to FP32, subtract recall minus shape at each layer and site in the same residual coordinates. Report mean variance explained by frame-0 training mean in each frame, before any refit. Separately for identity, stratify the evaluation families by identical noun token lengths, attribute positions and answer positions in both frames. Discard strata of size one from matching only. Center each edit vector at its own frame and stratum mean. Compute mean cosine on aligned families minus expected cosine under within-stratum reassignment. Permute the second frame within strata 9999 times, using the same permutation for all positions and layers. Assess attribute and answer sites at residual indices 28,32,40 only, requiring >=12 matched families, excess >=.10, and p<=.05/6. The embedding view controls the lexical edit.',
    'prediction': 'Target is same-family recall white-gray margin minus the same-family shape white-gray margin, calculated from the archived logits objective. Fit frame 0 only, compare mean and a fixed ridge kernel baseline on normalized noun embedding plus standardized lengths and positions. Add the edit vector after subtracting the train mean and scaling by native RMS distance in train; preserve ridge lambda .25, component weights 1. Require both frames have rho>=.40 and MAE >=10% better than strongest baseline to nominate a layer. Freeze all six possible layer/site pairs before output measurements. This descriptive nomination on exposed stimuli is not a causal claim.',
    'limits': 'A correspondence can reflect request-by-identity computation, including surface form or a downstream target shift. It need not encode true object colour or cause the final margin. Shape is a different request with no external shape truth for these prompts. Compare assay boundaries with Phase 3706 without reviving failed groups.',
}


def prepare(client, center):
    queries = {}
    for mode, term in [('method',METHOD),('q','物名中继'),('q','请求词交换'),('q','白色回忆')]:
        page = client.request('/runs?' + urlencode({mode:term,'limit':50}))
        queries[term] = {'total':page['total'],'ids':[row['id'] for row in page['items']]}
    if queries[METHOD]['total']:
        raise ValueError('This replay already exists')
    earlier = receipt_metadata(center,parent.OUT,('protocol.json','conclusion.json','frozen-candidates.json','questions.jsonl',parent.SCRIPT.name))
    if file_sha(parent.SCRIPT)!=earlier['files'][parent.SCRIPT.name]:
        raise ValueError('Native replay helper changed')
    prior = read(parent.OUT/'protocol.json')
    proofs = prior['analysis']['selection']['parents']
    for key,path in [('native',parent.FIELD_OUT),('reused_residual',parent.BASELINE),('reused_objective',parent.STABLE)]:
        print(f'Verifying native parent {key}.',flush=True)
        if receipt_metadata(center,path,tuple(proofs[key]['files'])) != proofs[key]:
            raise ValueError(f'Source changed: {key}')
    split = prior['analysis']['selection']['split']
    selection = dict(prior=earlier,parents=proofs,split=split,rules=RULES,probes=PROBES,seed=SEED)
    prior.update(title='只换属性词后的白色回忆残差与物名交互',
        objective='区分固定色形请求变化与同一物名跨问法重现的变化，并预测回忆分差。',
        principle='核对单 token 编辑和因果前缀，去除共用响应，匹配 token 几何后做家族重排与留出预测。',
        hypothesis='早层或问后位置的请求差分含可迁移物名依赖，并能提高对后续白灰分差的预测。',
        alternatives='直接词嵌入差、共用请求响应、词形和长度、以及晚层最终输出分差。',criteria=RULES['geometry']+' '+RULES['prediction'])
    prior['analysis'] = dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(selection),selection=selection,
                            required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(prior)
    check = client.preflight(prior)
    origin = proofs['native']['run_id']
    if not any(row['run_id']==origin and 'same_acquisition_key' in row['reasons'] for row in check['matches']):
        raise ValueError('Native acquisition proof not found')
    reg = client.start(check,RUN,'analysis_only','只复用开放原场，隔离请求词改动及跨问法物名效应。',origin)
    if reg['plan_sha']!=digest(prior) or reg['preflight_id']!=check['preflight_id']:
        raise ValueError('Registration mismatch')
    save(OUT/'protocol.json',prior)
    save(OUT/'preflight.json',check)
    save(OUT/'registration.json',reg)
    save(OUT/'centre-search.json',dict(queries=queries,parents=proofs,previous_analysis=earlier))
    shutil.copyfile(parent.OUT/'questions.jsonl', OUT/'questions.jsonl')


def paired(panels, keys):
    change, y, lex, sizes, metadata = [], [], [], [], []
    for key in keys:
        (r, x, m), (s, z, n) = (panels[key][a] for a in ('recall','shape'))
        changed = [i for i,(a,b) in enumerate(zip(r['input_ids'],s['input_ids'])) if a!=b]
        if (r['token_sites']!=s['token_sites'] or len(r['input_ids'])!=len(s['input_ids']) or changed!=[r['token_sites'][1]]
                or not np.array_equal(x[:,0],z[:,0]) or not np.array_equal(x[0,2],z[0,2])):
            raise ValueError(f'One-token geometry or negative control failed: {key}')
        change.append(x-z)
        y.append(m-n)
        lex.append(parent.unit(x[0,0]))
        sizes.append([len(r['noun_span']),*r['token_sites'][1:]])
        metadata.append(dict(case_id=r['case_id'],noun=r['noun'],family=r['family_id'],frame=r['frame'],
                             recall=r['archived_output'],shape=s['archived_output'],recall_margin=m,shape_margin=n,
                             request_ids=[r['input_ids'][changed[0]],s['input_ids'][changed[0]]]))
    return tuple(map(np.asarray,(change,y,lex,sizes)))+(metadata,)


def correspondence(test_a,test_b):
    strata = defaultdict(list)
    for i,(a,b) in enumerate(zip(test_a[3],test_b[3])):
        strata[tuple(a)+tuple(b)].append(i)
    valid = [ix for ix in strata.values() if len(ix)>1]
    indices = sorted(i for ix in valid for i in ix)
    if not indices:
        return None,[],[len(ix) for ix in strata.values()]
    a,b = [t[0].copy() for t in (test_a,test_b)]
    for ix in valid:
        a[ix] -= a[ix].mean(axis=0)
        b[ix] -= b[ix].mean(axis=0)
    a,b = parent.unit(a),parent.unit(b)
    dot = np.einsum('ilpd,jlpd->ijlp',a,b)
    rng = np.random.default_rng(SEED)
    order = np.broadcast_to(np.arange(len(a)),(9999,len(a))).copy()
    baseline = np.zeros(dot.shape[2:],dtype=np.float64)
    for ix in valid:
        order[:,ix] = np.array([rng.permutation(ix) for _ in range(len(order))])
        baseline += dot[np.ix_(ix,ix)].mean(axis=(0,1))*len(ix)/len(indices)
    matched = dot[indices,indices].mean(axis=0)
    permutations = dot[np.array(indices)[None,:],order[:,indices]].mean(axis=1)
    p = (1+(permutations>=matched-1e-7).sum(axis=0))/10000
    return (matched,baseline,matched-baseline,p),indices,[len(ix) for ix in strata.values()]


def kernel_model(train, tests, layer, site):
    delta,y,e,sizes,_ = train
    mean, std = sizes.mean(axis=0), sizes.std(axis=0)
    denom = np.where(std>0,std,1)
    geometry = (sizes-mean)/denom
    x = delta[:,layer,site].astype('d')
    center = x.mean(axis=0)
    radius = max(np.sqrt(np.square(x-center).sum(axis=1).mean()),1e-8)
    x = (x-center)/radius
    simple = e@e.T+geometry@geometry.T/geometry.shape[1]
    intercept = y.mean()
    ridge = .25*np.eye(len(y))
    weights = np.linalg.solve(simple+ridge,y-intercept)
    combined = np.linalg.solve(simple+x@x.T+ridge,y-intercept)
    output = []
    for d,_,f,b,_ in tests:
        fixed = f@e.T+((b-mean)/denom)@geometry.T/geometry.shape[1]
        corrected = fixed+((d[:,layer,site]-center)/radius)@x.T
        output.append(dict(constant=np.full(len(f),intercept),name_only=intercept+fixed@weights,request_edit=intercept+corrected@combined))
    return output


def analyse():
    parent.OUT = OUT  # Reuse the named logging wrapper, keeping this run's files separate.
    rules = read(OUT/'protocol.json')['analysis']['selection']['split']
    all_q = [q for q in lines(OUT/'questions.jsonl') if q['arm'] in ('recall','shape')]
    fit,held = sorted(rules['fit_families']),sorted(rules['eval_families'])
    adverse = sorted({q['family_id'] for q in all_q}-set(fit)-set(held))
    if (len(fit),len(held),len(adverse),len(all_q))!=(30,16,2,192):
        raise ValueError('Unexpected exposed split')
    panel = parent.load_panel({q['case_id']:q for q in all_q})
    train = paired(panel,[(f,0) for f in fit])
    tests = [paired(panel,[(f,frame) for f in held]) for frame in (0,1)]
    counter = [paired(panel,[(f,frame) for f in adverse]) for frame in (0,1)]
    identity,indices,strata = correspondence(*tests)
    dref = train[0].mean(axis=0)
    common = []
    for t in tests:
        sq = np.square(t[0]).sum(axis=(0,3))
        residual = np.square(t[0]-dref).sum(axis=(0,3))
        common.append(np.divide(sq-residual,sq,out=np.zeros_like(sq),where=sq>0).tolist())
    individual, scores = defaultdict(dict), {}
    for layer in PROBES:
        for site in (1,2):
            key = f'{layer}:{parent.SITES[site]}'
            predictions = kernel_model(train,tests+counter,layer,site)
            report = []
            for i,(t,pred) in enumerate(zip(tests+counter,predictions)):
                for idx, row in enumerate(t[-1]):
                    case = row['case_id']
                    individual[case].update(row,cohort='held' if i<2 else 'adverse',identity_stratum_retained=i<2 and idx in indices)
                    individual[case].setdefault('probes',{})[key] = {'margin_prediction':{m:float(v[idx]) for m,v in pred.items()},
                         'edit_norm':float(np.linalg.norm(t[0][idx,layer,site]))}
                if i<2:
                    maes = {k:float(np.abs(v-t[1]).mean()) for k,v in pred.items()}
                    report.append(dict(mae=maes,rho=parent.rho(pred['request_edit'],t[1]),
                        baseline_improvement=1.-maes['request_edit']/min(maes['constant'],maes['name_only'])))
            geom = None if identity is None else dict(zip(('matched','null','excess','p'),[float(v[layer,site]) for v in identity]))
            geom_pass = bool(geom and len(indices)>=12 and geom['excess']>=.1 and geom['p']<=.05/6)
            scores[key] = dict(geometry=geom,geometry_gate=geom_pass,forecast=report,
                prediction_gate=all(r['rho']>=.4 and r['baseline_improvement']>=.1 for r in report))
    np.savez(OUT/'paired-summary.npz',fit_mean=dref,identity_matched=identity[0] if identity else [],
             identity_null=identity[1] if identity else [],identity_excess=identity[2] if identity else [],
             identity_p=identity[3] if identity else [],common_template_r2=np.asarray(common))
    write_questions(OUT/'case_results.jsonl',list(individual.values()))
    save(OUT/'conclusion.json',dict(probes=scores,geometry_stratum_sizes=strata,matched_families=len(indices),
        one_token_pairs=66,heldout_families=16,opened_only=True,gpu_seconds=0,causal_edges_added=0,
        request_token_identity_is_a_component=True,independent_shape_truth=False))


def main():
    checked_dir(OUT,128*2**20,operation='白色原场单属性词及物名交互复算')
    client, center = Client(CENTER,token_file=TOKEN_FILE), Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(client,center)
    if not (OUT/'conclusion.json').exists():
        analyse()
    files = {'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
             'conclusion.json':'results','runtime.log':'log','paired-summary.npz':'evidence'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    files[SCRIPT.name] = 'script'
    shutil.copyfile(parent.SCRIPT,OUT/parent.SCRIPT.name)
    files[parent.SCRIPT.name] = 'reproducibility'
    manifest = OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt = read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','同题单请求词的物名依赖与跨问法验证。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
