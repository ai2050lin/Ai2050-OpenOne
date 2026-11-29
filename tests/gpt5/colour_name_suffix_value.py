"""Separate attention mass from the value carried by the unchanged post-name token."""
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys

import numpy as np

from flag_band_sources import ROOT, read, rows, save, file_sha, checked_dir, write_lines, digest, validate_plan
from deploy.test_archive_client import Client, runtime_identity

ENTRY = Path(__file__).resolve()
RESULT = ROOT/'tests/gpt5/result'
OUT = RESULT/'colour_name_suffix_value_v1'
OLD = RESULT/'routine-work'
SOURCE = 'run-2x8r779o'
BEHAVIOR = 'run-nqs49n29'
METHOD = 'colour-name-suffix-mass-value.v1'
INCREMENT = '在已归档同一词元、同一位置的后缀上，用 z=pV 分离答题位置改变注意力份额和该词元已携带不同值两种解释，并与绿灰旧档案的可辨识范围对照。'
RULE = dict(
    material='All 192 exact recorded botanical discovery prompts plus native B39 and first-token scores. Group by 24 original quartets; never use previously closed reserve. Each perturbation pair must have exact same total token count, absolute genus and epithet spans, last position, and identical full complement of the changed name span. The post-name source is one identical token at epithet end + 1. All items previously exposed.',
    formula='For each head, source, and exact pair, recover mean V = z/p (p >= 1e-7 at both endpoints). Separate total delta z into midpoint-V times delta p and midpoint-p times delta V. Use head-channel L2 (before O); retain archived native O-projected total distance separately. At a one-token source delta V is a true value vector difference up to recorded float32 precision. At multi-token sources it also reflects redistribution inside the span.',
    selection='Split 24 original quartets deterministically by hash of (method, family ID), first half for ranking and second for a descriptive check. Select one post-name reader from B1–B39 by max over heads of the smaller frame mean difference between the value component when changing genus and when changing epithet. Equal family weight; four valid pairs per family per frame required, >=8 families per frame for selection and for a reported direction. Rank using no output target, hold second half metrics until candidate file is saved. Check B0 same-token value invariance (<1e-6 max channel absolute deviation) for genus and epithet changes. Fixed direct comparison B28/H6. Report V norm, mass norm, actual z direction, O distance, all cases, all omitted pairs, both families and frames. A positive check is merely descriptive, no inference of colour specificity or causal mediation.',
    coverage='Audit local assets against verified centre receipts for the original green/gray and other native-name runs. Report missing source-separated Q/K/V, adjacent boundary and active rescue artifacts. No model forward, no target or threshold retuning, no old reserve reopening.',
)
PARENTS = (
    (SOURCE,('questions.jsonl','protocol.json','conclusion.json','case_results.jsonl','discovery-summary.npz')+
        tuple(f'source-values-B{b:02d}-{b+4:02d}.npz' for b in range(0,40,5))),
    (BEHAVIOR,('case_results.jsonl','discovery-0-B39.npz','discovery-96-B39.npz')),
    ('run-7tfvu44i',('heldout-native.npz','protocol.json')),
    ('run-bt3tadh4',('historical-native.npz','protocol.json')),
    ('run-2sm4bccw',('discovery-positions.npz','discovery-B39.npz','protocol.json')),
    ('run-ilxzq0n5',('discovery-positions.npz','discovery-B39.npz','protocol.json')),
    ('run-w9l1it94',('conclusion.json','protocol.json')),
)


def freeze(token):
    checked_dir(OUT, 120*2**20, operation='冻结物名后同一 token 的值分解')
    client = Client(token_file=token)
    matches = []
    for key, query in [('method',METHOD),('q','后缀转送'),('q','名字后'),('q','属名'),('q','归一化值'),('q','绿灰')]:
        found = client.request('/runs?'+urlencode({key:query,'limit':40}))
        items = [{k:r.get(k) for k in ('id','reason','state')} for r in found['items']]
        matches.append(dict(query=query,total=found['total'],items=items))
    if matches[0]['total']:
        raise RuntimeError('Exact method is already registered')
    parents = {}
    for folder, files in PARENTS:
        local = read(OLD/folder/'server-receipt.json')
        ack = client.request('/runs/'+local['run_id']+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        indexed = {a['name']:a['sha256'] for a in ack['artifacts']}
        parents[folder] = dict(run=ack['run_id'],receipt=ack['receipt_sha256'],sha256={n:indexed[n] for n in files})
    history = dict(matches=matches,parents=parents,increment=INCREMENT)
    save(OUT/'history.json',history)
    original = OLD/SOURCE/'questions.jsonl'
    questions = OUT/'questions.jsonl'
    shutil.copyfile(original,questions)
    cases = rows(questions)
    families = sorted({r['family_id'] for r in cases}, key=lambda s:digest([METHOD,s]))
    assert len(cases)==192 and len(families)==24
    p = read(OLD/SOURCE/'protocol.json')
    code = file_sha(ENTRY)
    folio = dict(fit=families[:12],comparison=families[12:])
    plan = p | dict(title='同一名称后继词元是否已经携带植物身份？',
        objective=INCREMENT, principle=RULE['formula'], criteria=RULE['selection'],
        hypothesis='保持后继词元的 ID 和位置时，属名变化仍可改变回答处读取的该词元值。',
        alternatives='答案位置只改变注意力概率，后继词元值没有变化；值只表达广义身份或语境。',
        entrypoint_sha256=code,execution_args=['analyse'],
        dataset=p['dataset'] | dict(id=METHOD,revision='1',content_sha256=file_sha(questions),
            split_manifest_sha256=digest(folio),exposure=RULE['material']),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),
            selection=dict(rules=RULE,history=file_sha(OUT/'history.json'),split=folio,cpu_environment=digest(runtime_identity())),
            required_artifact_roles=['questions','case_results','results']))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    preflight = client.preflight(plan)
    source = parents[SOURCE]['run']
    assert any(m['run_id']==source and 'same_acquisition_key' in m['reasons'] for m in preflight['matches'])
    save(OUT/'preflight.json',preflight)
    registration = client.start(preflight,'colour-suffix-'+digest(plan)[:19],'analysis_only',INCREMENT,source)
    save(OUT/'registration.json',registration)
    shutil.copyfile(ENTRY,OUT/'test.py')
    print([(x['query'],x['total']) for x in matches],flush=True)


def compare_pairs(questions):
    items = {(r['family_id'],r['frame'],r['i'],r['j']):n for n,r in enumerate(questions)}
    pairs = []
    for ix,a in enumerate(questions):
        for factor,index,location in [('genus',a['i'],'g_positions'),('epithet',a['j'],'e_positions')]:
            if index:
                continue
            identity = (a['family_id'],a['frame'])
            jx = items[identity+((1,a['j']) if factor=='genus' else (a['i'],1))]
            b = questions[jx]
            pos = a['e_positions'][-1]+1
            same = all(a[k]==b[k] for k in ('g_positions','e_positions','reads'))
            x,y = a['input_ids'],b['input_ids']
            same = same and len(x)==len(y) and all(k in a[location] or u==v for k,(u,v) in enumerate(zip(x,y)))
            assert x[pos]==y[pos] if same else True
            pairs.append(dict(case_id=a['case_id']+' → '+b['noun'], left=ix,right=jx,factor=factor,frame=a['frame'],
                family=a['family_id'], position=pos, token_id=x[pos], matched=same, a=a['noun'],b=b['noun']))
    return pairs


def components(z,p):
    """Exact product identity evaluated in float64 against archived float32 data."""
    valid = (p>=1e-7).all(axis=-1)
    v = np.divide(z,p[...,None],out=np.zeros_like(z),where=(p>=1e-7)[...,None])
    dm = v.mean(axis=-2)*(p[...,1]-p[...,0])[...,None]
    dv = p.mean(axis=-1)[...,None]*(v[...,1,:]-v[...,0,:])
    dz = z[...,1,:]-z[...,0,:]
    error = np.max(np.abs((dm+dv-dz)[valid]),initial=0)
    assert error<1e-10
    n = np.stack([np.linalg.norm(a,axis=-1) for a in (dm,dv,dz)],axis=-1)
    return np.where(valid[...,None],n,np.nan),v,valid,float(error)


def family_differences(values,pairs,families):
    result = []
    for frame in (0,1):
        scores = []
        for fam in families:
            sel = [[i for i,p in enumerate(pairs) if p['family']==fam and p['frame']==frame and p['factor']==f]
                   for f in ('genus','epithet')]
            assert all(len(s)==2 for s in sel)
            scores.append(values[sel[0]].mean(axis=0)-values[sel[1]].mean(axis=0))
        score = np.stack(scores)
        n = np.sum(np.isfinite(score),axis=0)
        result.append((np.divide(np.nansum(score,axis=0),n,out=np.full(n.shape,np.nan),where=n>=8),n))
    return result


def analyse():
    work = OUT
    question_path = OUT/'questions.jsonl'
    registration = read(OUT/'registration.json')
    assert registration['state']=='running'
    run = registration['id']
    plan = read(question_path.parent/'protocol.json')
    choice = plan['analysis']['selection']
    assert file_sha(ENTRY)==plan['entrypoint_sha256'] and file_sha(question_path)==plan['dataset']['content_sha256']
    assert file_sha(OUT/'history.json')==choice['history']
    history = read(OUT/'history.json')
    for folder,entry in history['parents'].items():
        for name,sha in entry['sha256'].items():
            assert file_sha(OLD/folder/name)==sha
        print('Verified archived input files',folder,flush=True)
    qs = rows(question_path)
    ids = [q['case_id'] for q in qs]
    pairs = compare_pairs(qs)
    left,right = [np.array([p[k] for p in pairs]) for k in ('left','right')]
    pi = np.stack((left,right),axis=-1)
    matched = np.array([p['matched'] for p in pairs])
    original = OLD/SOURCE
    with np.load(original/'discovery-summary.npz',allow_pickle=False) as archived:
        assert archived['ids'].tolist()==ids
        mass,dist = archived['mass'],archived['distance']
    assert len(pairs)==192
    # dimensions: pair, block, head, region, component
    norms = np.full((len(pairs),40,40,3,3),np.nan,dtype=np.float32)
    error = 0.
    invariance = []
    for start in range(0,40,5):
        with np.load(original/f'source-values-B{start:02d}-{start+4:02d}.npz',allow_pickle=False) as field:
            assert field['ids'].tolist()==ids and field['roles'].tolist()==['genus','epithet','next']
            for b,z in zip(field['layers'],field['bits'],strict=True):
                p = mass[:,b][pi].transpose(0,2,3,1).astype('float64')
                values = z[pi].transpose(0,2,3,1,4).astype('float64')
                stats,v,valid,err = components(values,p)
                norms[:,b] = np.where(matched[:,None,None,None],stats,np.nan)
                error = max(error,err)
                if b==0:
                    suffix_diff = np.max(np.abs(v[:,:,2,1]-v[:,:,2,0]),axis=-1)
                    control = valid[:,:,2]&matched[:,None]
                    invariance = [float(suffix_diff[control].max()),int(control.sum())]
        print('Separated value and mass after block',start+4,flush=True)
    assert invariance[0]<1e-6 and invariance[1]>0
    fit = family_differences(norms[:,:,:,2,1],pairs,choice['split']['fit'])
    score = np.minimum(*[x[0] for x in fit])
    score[0]=np.nan
    block,head = (int(v) for v in np.unravel_index(np.nanargmax(score), score.shape))
    candidate = dict(block=block,head=head,score=[float(a[block,head]) for a,_ in fit],
                     families=[int(n[block,head]) for _,n in fit], purpose='post-name V change on genus replacement')
    save(work/'candidate.json',candidate)
    comparison = family_differences(norms[:,:,:,2,1],pairs,choice['split']['comparison'])
    confirm = [{ 'effect':float(a[block,head]) if np.isfinite(a[block,head]) else None,
                 'n':int(n[block,head]) } for a,n in comparison]
    parents = {r['case_id']:r for r in rows(OLD/BEHAVIOR/'case_results.jsonl') if r['stage']=='discovery'}
    screen = {r['case_id']:r for r in rows(original/'case_results.jsonl')}
    for q in qs:
        x,y = parents[q['case_id']],screen[q['case_id']]
        assert x['output']==y['output'] and x['first_token_id']==y['top'] and all(y['original_bits'].values())
    units = read(original/'conclusion.json')['candidate']['units']
    gu = {}
    for suffix in (0,96):
        with np.load(OLD/BEHAVIOR/f'discovery-{suffix}-B39.npz',allow_pickle=False) as f:
            for i,key in enumerate(f['ids'].tolist()):
                gu[key] = np.stack([f[k][i,units].astype(np.uint32)<<16 for k in ('g','u','a')]).view(np.float32)
    assert set(gu)==set(ids)
    heads = (('direct',28,6),('post_name',block,head))
    for i,r in enumerate(pairs):
        a,b = (qs[r[k]] for k in ('left','right'))
        r['stage'] = 'fit' if r['family'] in choice['split']['fit'] else 'comparison'
        r['prompt_pair'] = [a['prompt'],b['prompt']]
        r['output_pair'] = [parents[z]['output'] for z in (a['case_id'],b['case_id'])]
        r['reference_pair'] = [a['expected'],b['expected']]
        r['b39_gu_product'] = [gu[a['case_id']].tolist(),gu[b['case_id']].tolist()]
        r['heads'] = {}
        for key,layer,h in heads:
            k = 0 if key=='direct' else 2
            pieces = norms[i,layer,h,k]
            r['heads'][key] = dict(block=layer,head=h,source=('genus' if k==0 else 'first post-name token'),
                mass=mass[pi[i],layer,h,k].tolist(),
                decomposition=[float(v) if np.isfinite(v) else None for v in pieces],
                out_projection_l2=float(dist[r['left'],layer,h,k,int(r['factor']=='epithet')]))
    write_lines(work/'case_results.jsonl',pairs)
    # Preserve the square root sum in head channels and the original O norms as distinct measures.
    np.savez_compressed(work/'source-component-norms.npz',ids=[p['case_id'] for p in pairs],
        norm=norms[:,:,:,2,:],names=['mass term','value term','total'])
    save(work/'conclusion.json',dict(run=run,n_prompts=len(qs),pairs=len(pairs),matched=int(matched.sum()),
        candidate=candidate,comparison=confirm,errors_max=error,b0_same_token=invariance,units=units,
        passes_comparison=all(v['effect'] is not None and v['effect']>0 for v in confirm),
        historical_missing=dict(photo='Answer-position head128, probabilities and B39 are retained. Per-source values and the exact post-name state needed for this decomposition are absent.',
          alias='Three residual positions and B39 are retained. Source-specific query weights and V vectors are absent. The archive cannot separate a final-attention source edge from residual bypass.'),
        model_forward=False,interventions=0))
    print('Completed',candidate,confirm,'B0 invariance',invariance,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        analyse()
