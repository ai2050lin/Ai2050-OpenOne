"""Audit fixed Qwen3-14B colour groups on verified B39 native endpoint archives."""

from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
import random
import shutil
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np

from audit_same_colour_holdout_readiness import name_key
from colour_community_graph import trade
from colour_lab_missing_acquisition_audit import CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan
from frozen_request_capacity import taxonomy
from run_colour_lab_site_capture import assert_closed


BASE = Path(__file__).resolve().parent / 'result'
GRAPH = BASE / 'colour_word_communities_v1'
GRADIENT = BASE / 'colour_gradient_groups_v1'
CAUSAL = BASE / 'photo_colour_native_coverage_v1'
OUT = BASE / 'colour_community_fixed_groups_v1'
METHOD = 'qwen14-fixed-colour-groups-absolute-conditional-coattribution.v1'
RUN = 'qwen14-fixed-colour-groups-absolute-conditional-coattribution-v1'
LABELS = ('black','brown','gray','green','red','white')
INPUTS = {
    GRAPH:('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json','holdout-fields.npz','validation.json'),
    GRADIENT:('protocol.json','frozen-groups.json','conclusion.json'),
    CAUSAL:('protocol.json','conclusion.json','replay-native.npz'),
}
FROZEN = {
    'group_ids':[f'candidate_{colour}' for colour in LABELS] + ['causal_gray','causal_green'],
    'groups':'No refit. Six Phase 3655 named groups, two historically intervened 32-unit groups.',
    'eligibility':'Use archived Phase 3537 native_valid, unique named representative per source-family-frame, same snapshot. Remove names, first noun senses and direct parents shared with all 115 Phase 3655 CoDa families. This is an archival reassessment, not a prospective lockbox.',
    'primary':'Frame 1, actual basic-colour first token. Top 5 abs(A*grad log p(actual token)) of all B39 units, fixed stable tie ordering. Split on domain and exact output token ID, at least 4 independent families per stratum. Retain sign in case data.',
    'statistic':'Sum within-group pairs selected in each prompt, across strata. Compare with fixed-margin shuffles preserving each row width and each unit’s frequency within each stratum, 999 steps of Monte Carlo sampling, deterministic seed 368610, 50 curveball trades between samples. Expected counts computed analytically.',
    'screen':'At least 24 families and 3 strata, nondegenerate summed null, observed greater than the conditional expectation, p≤.05 Bonferroni for eight groups. Reused archive and approximate permutation null do not establish causal effects.',
    'secondary':'Frame 0 and 1, actual colour token cases; group signed-share minus equal-size frozen controls and same-colour vs other-colour differences. Report descriptive-only counts, no inference from very small colour cells.',
    'preserve':'No new forwards, no weights, no lockbox reads, no outcome-driven group memberships.',
}


def log(message):
    stamp = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')
    print(stamp,message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(stamp,message,file=stream,flush=True)


def parent_receipt(archive, folder, names):
    local = read(folder/'server-receipt.json')
    stable = {key:value for key,value in local.items() if key not in ('receipt_sha256','readback_verified')}
    if not local['readback_verified'] or local['archive_state']!='server_verified' or digest(stable)!=local['receipt_sha256']:
        raise ValueError('Historical local receipt does not verify')
    files = {a['name']:a['sha256'] for a in local['artifacts'] if a['availability']=='uploaded' and a['name'] in names}
    if set(files)!=set(names) or any(file_sha(folder/name)!=value for name,value in files.items()):
        raise ValueError('Input differs from the historical receipt')
    path = '/runs/'+local['run_id']+'/receipt'
    proof = {'run_id':local['run_id'],'historical_receipt_sha256':local['receipt_sha256'],'files':files}
    try:
        live=archive.request(path+'?verify=true')
    except RuntimeError as exc:
        if folder==GRAPH or not str(exc).startswith(f'archive HTTP 404 at {path};'):
            raise
        return proof | {'status':'historical_local_verified_current_center_404'}
    available = {a['name']:a['sha256'] for a in live['artifacts'] if a['availability']=='uploaded'}
    if not live['readback_verified'] or live['archive_state']!='server_verified' or any(available.get(k)!=v for k,v in files.items()):
        raise ValueError('Requested parent inputs do not match the currently verified center manifest')
    return proof | {'status':'current_center_verified','current_receipt_sha256':live['receipt_sha256']}


def prepare(archive):
    parents = {folder.name:parent_receipt(archive,folder,names) for folder,names in INPUTS.items()}
    log('Verified the current native-field parent and matched two historical group references against their local receipts.')
    queries = []
    for field,term in (('method',METHOD),('q','神经元社区'),('q','共归因'),('q','颜色梯度组'),('q','co-occurrence')):
        rows = []
        offset = 0
        while True:
            page = archive.request('/runs?' + urlencode({field:term,'offset':offset,'limit':200}))
            rows.extend(r['id'] for r in page['items'])
            offset += len(page['items'])
            if not page['items'] or offset >= page['total']:
                break
        if len(set(rows)) != page['total']:
            raise ValueError('Incomplete research archive search')
        queries.append({'query':term,'run_ids':rows})
    if queries[0]['run_ids']:
        raise ValueError('Exact study already registered')
    save(OUT/'centre-search.json',{'parents':parents,'queries':queries})
    plan = read(GRAPH/'protocol.json')
    snapshots = {read(folder/'protocol.json')['acquisition']['model_snapshot'] for folder in INPUTS}
    if len(snapshots) != 1:
        raise ValueError('Parent model snapshots do not match')
    plan.update(title='无档案颜色 · Goodfire 固定神经元组的同首词共入选复核',
                objective='检验颜色组的实际原生组员关系及其在异来源已归档题上的条件共入选。',
                principle='本色归因候选和历史干预组分别冻结，比较同词频率约束下的共同入选。',
                hypothesis='部分固定色组的成员在相同输出词条件下共同参与，超过各成员常见程度的解释。',
                alternatives='组内重叠来自不同颜色共享的末层读出、出词先验或词形，频率本身可解释共现。',
                criteria=FROZEN['screen'])
    dependency_files = ('colour_community_graph.py','frozen_request_capacity.py','audit_same_colour_holdout_readiness.py')
    selection = {'parents':parents,'rules':FROZEN,
                 'dependencies':{name:file_sha(Path(__file__).with_name(name)) for name in dependency_files}}
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),selection=selection,
                            scoring_sha256=digest(selection),required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(GRAPH/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check = archive.preflight(plan)
    source = parents[GRAPH.name]['run_id']
    if not any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing acquisition lineage')
    save(OUT/'preflight.json',check)
    reg = archive.start(check,RUN,'analysis_only','在已归档原场比较固定色组的共同入选，检验独立于选词边际频率的新增信息。',source)
    if reg['plan_sha'] != digest(plan):
        raise ValueError('Wrong registered plan')
    save(OUT/'registration.json',reg)


def fixed_groups():
    parent = read(GRADIENT/'frozen-groups.json')
    efficacy = read(GRADIENT/'conclusion.json')
    groups = {f'candidate_{k}':parent['candidates'][k] for k in LABELS}
    groups.update({f'causal_{k}':efficacy['historical_candidates'][k]['units'] for k in ('gray','green')})
    if any(len(set(units))!=32 or any(not 0<=u<17408 for u in units) for units in groups.values()):
        raise ValueError('Unexpected group membership')
    historical = read(CAUSAL/'conclusion.json')
    if set(groups['causal_gray']) | set(groups['causal_green']) != set(historical['unit_ids']):
        raise ValueError('Intervened group union differs from the native causal receipt')
    controls = {key:parent[key] for key in ('pooled','static')}
    if any(len(set(units))!=32 for units in controls.values()):
        raise ValueError('Unequal fixed budgets')
    old_names = {name_key(noun) for split in parent['splits'].values() for names in split.values() for noun in names}
    assert len(old_names)==115
    return groups,controls,old_names


def eligible_fields(groups,controls,old_names):
    primary,exceptions,taxon = taxonomy()

    def sense(noun):
        text = name_key(noun).replace(' ','_')
        return primary.get(text) or next((primary[s] for s in exceptions.get(text,()) if s in primary),None)

    old_senses = {sense(noun) for noun in old_names} - {None}
    old_parents = {p for s in old_senses for p in taxon[s][1]}
    metadata = {r['case_id']:r for r in lines(GRAPH/'case_results.jsonl') if r['split']=='holdout'}
    fields=[]
    outputs={}
    counts=Counter()
    with np.load(GRAPH/'holdout-fields.npz',allow_pickle=False) as stored:
        ids = stored['ids'].tolist()
        attrs = stored['attr']
        if set(ids)!=metadata.keys() or len(set(ids))!=len(ids) or attrs.shape!=(len(ids),17408) or not np.isfinite(attrs).all():
            raise ValueError('Native rows lack aligned ids or finite values')
        for case_id,row in zip(ids,attrs):
            entry = metadata[case_id]
            if not (entry['assignment']=='name' and entry['representative'] and entry['colour'] and entry['native_valid'] and entry['ties']==1):
                counts['selection_nonbasic_tie_or_invalid'] += 1
                continue
            sid = sense(entry['name'])
            if name_key(entry['name']) in old_names or sid in old_senses or (sid and set(taxon[sid][1]) & old_parents):
                counts['exact_name_sense_or_parent_overlap'] += 1
                continue
            if not sid:
                counts['missing_dictionary_first_sense'] += 1
                continue
            key = (entry['domain'],entry['family'],entry['frame'])
            if key in outputs:
                raise ValueError('Duplicate family/frame in panel')
            outputs[key] = case_id
            denom = np.abs(row).sum(dtype=np.float64)
            top = np.argsort(-np.abs(row),kind='stable')[:5].tolist()
            if not denom or row[top[-1]]==0:
                counts['zero_attribution'] += 1
                continue
            scores = {g:float(row[u].sum(dtype=np.float64)/denom) for g,u in (groups|controls).items()}
            fields.append({'case_id':case_id,'family':entry['family'],'domain':entry['domain'],'frame':entry['frame'],
                           'name':entry['name'],'word':entry['word'],'top_id':entry['top_id'],
                           'token_position':entry['position'],'input_token':entry['input_token'],
                           'top5':[{'unit':u,'signed_attribution':float(row[u])} for u in top],
                           'signed_share':scores})
    return fields,dict(counts)


def screen_groups(fields, groups):
    by = defaultdict(list)
    for row in fields:
        if row['frame']==1:
            by[row['domain'],row['top_id']].append(row)
    chosen = {label:rows for label,rows in sorted(by.items()) if len(rows)>=4}
    trials = [[{v['unit'] for v in r['top5']} for r in bucket] for bucket in chosen.values()]
    units = list(map(set,groups.values()))

    def metric(panel):
        hits = [[len(s & u) for bucket in panel for s in bucket] for u in units]
        return np.array([sum(n*(n-1)//2 for n in g) for g in hits],dtype=int)

    approx = np.zeros(len(groups))
    for panel in trials:
        counts = Counter(u for row in panel for u in row)
        for i,g in enumerate(units):
            approx[i] += sum(counts[a]*counts[b]/len(panel) for a,b in combinations(sorted(g),2))
    observed = metric(trials)
    rng = random.Random(368610)
    null = np.zeros((999,len(groups)),dtype=int)
    if trials:
        for panel in trials:
            trade(panel,500,rng)
        for i in range(len(null)):
            for panel in trials:
                trade(panel,50,rng)
            null[i] = metric(trials)
    minimum = sum(map(len,trials))>=24 and len(trials)>=3
    result = {}
    for i,key in enumerate(groups):
        p = (1+int(np.count_nonzero(null[:,i]>=observed[i])))/(len(null)+1)
        bounds = [int(null[:,i].min()),int(null[:,i].max())]
        passed = minimum and bounds[0]!=bounds[1] and observed[i]>approx[i] and p*len(groups)<=.05
        result[key]={'observed_pairs':int(observed[i]),'independence_expected':float(approx[i]),'null_mean':float(null[:,i].mean()),
                     'null_range':bounds,'p_adjusted':min(p*len(groups),1),'passed':bool(passed)}
    return {'strata':{f'{a}/{b}':len(rows) for (a,b),rows in chosen.items()}, 'scope_gate':minimum,
            'families':sum(map(len,trials)),'groups':result},null


def descriptive(fields,groups):
    report={}
    for group in groups:
        hue = group.split('_')[-1]
        report[group]={}
        for frame in (0,1):
            rows = [r for r in fields if r['frame']==frame]
            actual = [r for r in rows if r['word']==hue]
            other = [r for r in rows if r['word']!=hue]
            details = {}
            for control in ('pooled','static'):
                x = [r['signed_share'][group]-r['signed_share'][control] for r in actual]
                y = [r['signed_share'][group]-r['signed_share'][control] for r in other]
                details[control] = {'within_case_advantage':float(np.mean(x)) if x else None,
                                    'oncolour_vs_offcolour_advantage':float(np.mean(x)-np.mean(y)) if x and y else None}
            report[group][str(frame)] = {'on_colour_n':len(actual),'off_colour_n':len(other),'relative_signed_share':details}
    return report


def analyse():
    log('Reading fixed memberships and full native B39 attribution rows.')
    groups,controls,old_names = fixed_groups()
    fields,excluded = eligible_fields(groups,controls,old_names)
    save(OUT/'fixed-groups.json',{'groups':groups,'controls':controls,'snapshot':read(GRAPH/'protocol.json')['acquisition']['model_snapshot']})
    log(f'Comparing internal pairs on {len(fields)} eligible archived named cases.')
    screened,null = screen_groups(fields,groups)
    overlap = [{'groups':[a,b],'shared':sorted(set(groups[a]) & set(groups[b])),
                'jaccard':len(set(groups[a]) & set(groups[b]))/len(set(groups[a]) | set(groups[b]))}
               for a,b in combinations(groups,2)]
    reverse=Counter(u for g in groups if g.startswith('candidate_') for u in groups[g])
    named={'unique':len(reverse),'in_multiple_groups':sum(v>1 for v in reverse.values()),
           'greatest_membership':max(reverse.values()),'most_shared':sorted(u for u,v in reverse.items() if v==max(reverse.values()))}
    crossing = {k:sorted(set(v)&{8578,720,6346,16269}) for k,v in groups.items()}
    save(OUT/'case_results.json',{'case_ids_and_b39_readouts':fields,'membership_intersections':overlap})
    np.save(OUT/'permutation-counts.npy',null,allow_pickle=False)
    save(OUT/'conclusion.json',{'new_model_forwards':0,'interventions':0,'kept_cases':len(fields),'exclusions':excluded,
         'six_candidate_membership':named,'pairs':screened,'historic_four_overlap':crossing,
         'cross_objective_transfer':descriptive(fields,groups),
         'previous_edge_test_confirmed':read(GRAPH/'conclusion.json')['confirmed'],
         'old_gray_green_intersection':sorted(set(groups['causal_gray'])&set(groups['causal_green']))})
    log('Group membership and conditional permutation score completed. No new GPU runs.')


def finish(center,archive):
    roles = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol','runtime.log':'log',Path(__file__).name:'script'}
    roles.update(dict.fromkeys(('centre-search.json','preflight.json','registration.json','fixed-groups.json','permutation-counts.npy','研究结果.md'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'} for name,role in roles.items()]})
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(RUN,manifest,'completed','复用旧 B39 原场复算固定颜色组的条件共入选。')
    assert receipt['readback_verified'] and receipt['archive_state']=='server_verified'
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],len(receipt['artifacts']),flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('analyse','archive'))
    stage=parser.parse_args().stage
    checked_dir(OUT,128*2**20,operation='Qwen3-14B 颜色原生神经元固定组 CPU 复算')
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if stage=='archive':
        finish(center,archive)
        return
    if not (OUT/'registration.json').exists():
        prepare(archive)
    if not (OUT/'conclusion.json').exists():
        analyse()


if __name__=='__main__':
    main()
