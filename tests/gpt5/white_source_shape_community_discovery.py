"""Find repeatable co-attribution groups on the frozen open white panel."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import random
import shutil
from time import monotonic

import networkx as nx
import numpy as np

from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    parent_receipt, read, readback, save, validate_plan,
)
from white_source_shape_community_preregister import OUT as RULES_OUT, ARMS, RULES, SEED
from white_source_shape_field_discovery import OUT as FIELD_OUT
from white_source_shape_field_calibration import OUT as BASELINE
from white_source_shape_field_calibration_v2 import OUT as STABLE
from white_source_shape_field_preflight import lines


OUT = FIELD_OUT.parent/'white_source_shape_community_discovery_v1'
SOURCE = Path(__file__)
RUN = 'qwen14-white-source-shape-community-discovery-v1'
METHOD = 'qwen14-white-source-shape-community-discovery.v1'
HISTORICAL = FIELD_OUT.parent/'colour_community_fixed_groups_v1'
UNITS = 17408
FEATURES = 40*3*UNITS
TRACKS = ('shared','recall','copy')
RESAMPLES = 4999
ARM_INDEX = {arm:i for i,arm in enumerate(ARMS)}


def progress(message):
    print(message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(message,file=stream,flush=True)


def prepare(archive):
    exact = archive.request(f'/runs?method={METHOD}&limit=1')
    if exact['total']:
        raise ValueError('Use the existing analysis record')
    if not read(FIELD_OUT/'conclusion.json')['passed'] or not read(FIELD_OUT/'readback.json')['all_objects_read_back']:
        raise ValueError('Complete, privately read-back native fields are required')
    field_rows = read(FIELD_OUT/'case_results.json')
    shards = tuple(sorted({r['artifact'] for r in field_rows if 'artifact' in r}))
    proof = {
        'rules':parent_receipt(archive,RULES_OUT,('frozen-graph-rules.json','protocol.json','conclusion.json')),
        'full_fields':parent_receipt(archive,FIELD_OUT,('case_results.json','questions.jsonl','protocol.json','conclusion.json',*shards)),
        'reused_values':parent_receipt(archive,BASELINE,('native-00.npz',)),
        'reused_attribution':parent_receipt(archive,STABLE,('native-attribution-v2.npz',)),
        'white_b39_reference':parent_receipt(archive,HISTORICAL,('fixed-groups.json',)),
    }
    if any(r['status']!='current_center_verified' for r in proof.values()):
        raise ValueError('One or more source artifacts did not verify')
    frozen = read(RULES_OUT/'frozen-graph-rules.json')
    if frozen['rules'] != RULES or digest(frozen)!=read(RULES_OUT/'conclusion.json')['frozen_rules_sha256']:
        raise ValueError('Analysis changed after preregistration')
    protocol = read(FIELD_OUT/'protocol.json')
    protocol.update(title='相同白色首词的跨层共归因群开放发现复核',
                    objective='判断是否有同输出词跨来源共用、回忆偏好或抄色偏好的原生单元群。',
                    principle='预注册家族与句式隔离、同层激活对照、固定边际空模型以及另属性和灰色对照。',
                    hypothesis='部分冻结群可在另一套问法保留超额共现和来源选择性。',
                    alternatives='常见单元的共同入选、晚层通用出词、梯度差别由后续上下文导致。',
                    criteria='先冻结成员和匹配对照，再看第二套问法和分析隔离家族的共现与对照。')
    selection = {'frozen':frozen,'parent_receipts':proof}
    protocol['analysis'] = {'method_version':METHOD,'code_sha256':file_sha(SOURCE),
        'scoring_sha256':digest(selection),'selection':selection,
        'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(protocol)
    check = archive.preflight(protocol)
    origin = proof['full_fields']['run_id']
    if not any(r['run_id']==origin and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing exact native acquisition lineage')
    save(OUT/'preflight.json',check)
    save(OUT/'centre-search.json',{'exact_method_matches':0,'sources':proof})
    save(OUT/'protocol.json',protocol)
    shutil.copyfile(FIELD_OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SOURCE,OUT/SOURCE.name)
    registered = archive.start(check,RUN,'analysis_only','严格复用白色同 token 开放原场，冻结分组后才打开分析隔离家族。',origin)
    if registered['plan_sha']!=digest(protocol):
        raise ValueError('Registered plan differs')
    save(OUT/'registration.json',registered)


def case_fields(questions, want_a):
    target = {q['case_id']:q for q in questions}
    indexed = defaultdict(list)
    for row in read(FIELD_OUT/'case_results.json'):
        if row['case_id'] in target:
            attr_file = FIELD_OUT/row['artifact'] if 'artifact' in row else STABLE/row['parent_attribution']['name']
            a_file = attr_file if 'artifact' in row else BASELINE/row['parent_native_values']['name']
            indexed[attr_file,a_file].append((row['case_id'],row['artifact_row']))
    seen = set()
    start = monotonic()
    for files,rows in indexed.items():
        af,rawf = files
        with np.load(af,allow_pickle=False) as archive:
            ids = archive['ids'].tolist()
            attr = archive['attribution']
            if attr.shape!=(len(ids),2,40,3,UNITS):
                raise ValueError('Attribution tensor geometry differs')
            raw = None
            if want_a:
                if af==rawf:
                    raw = archive['a']
                else:
                    with np.load(rawf,allow_pickle=False) as other:
                        if other['ids'].tolist()!=ids:
                            raise ValueError('Reused native values and stable attribution have differing IDs')
                        raw = other['a']
            for case,i in rows:
                if ids[i]!=case or case in seen:
                    raise ValueError('Case/archive index differs from the native acquisition')
                seen.add(case)
                a = None if raw is None else (raw[i].astype(np.uint32)<<16).view(np.float32)
                yield target[case],attr[i].reshape(2,-1),a
        elapsed = monotonic()-start
        progress(f'Read {len(seen)}/{len(target)} filtered rows; elapsed {elapsed:.1f}s, ETA {elapsed*(len(target)-len(seen))/max(len(seen),1):.1f}s.')
    if seen!=set(target):
        raise ValueError('Missing rows in a frozen analysis split')


def top_positive(values,k):
    if values.ndim!=1 or not np.isfinite(values).all():
        raise ValueError('Invalid native attribution row')
    cut = max(0.,float(np.partition(values,max(0,len(values)-k))[max(0,len(values)-k)]))
    chosen = np.flatnonzero(values>cut)
    if cut>0:
        chosen = np.concatenate((chosen,np.flatnonzero(values==cut)[:k-len(chosen)]))
    return set(chosen.tolist())


def track_rows(events, family_order):
    result = {key:[] for key in TRACKS}
    for f in family_order:
        r,c = events[f]['recall'],events[f]['copy']
        result['shared'].append(r&c)
        result['recall'].append(r-c)
        result['copy'].append(c-r)
    return result


def propose(rows):
    margin = Counter(x for s in rows for x in s)
    joint = Counter(e for s in rows for e in combinations(sorted(s),2))
    n = len(rows)
    edges = [(a,b,v,v-margin[a]*margin[b]/n) for (a,b),v in joint.items() if v>=4 and v-margin[a]*margin[b]/n>=1.]
    edges.sort(key=lambda z:(-z[3],-z[2],z[0],z[1]))
    graph = nx.Graph()
    graph.add_weighted_edges_from((a,b,gain) for a,b,_,gain in edges[:512])
    communities = {}
    if graph.number_of_edges():
        for r in RULES['partition']['resolutions']:
            for g in nx.community.louvain_communities(graph,resolution=r,seed=SEED):
                if 2<=len(g)<=12:
                    ids = tuple(sorted(g))
                    weight = sum(graph[a][b]['weight'] for a,b in combinations(ids,2) if graph.has_edge(a,b))
                    communities[ids] = weight/(len(ids)*(len(ids)-1)/2)
    out = sorted(communities.items(),key=lambda pair:(-pair[1],pair[0]))[:3]
    return [{'members':list(ids),'discovery_density':weight} for ids,weight in out]


def matched_groups(members,popular,rms,rng):
    pools = []
    within = np.arange(UNITS)
    for node in members:
        coords = node//UNITS*UNITS+within
        rms_ok = (rms[coords]>=rms[node]/2**.25)&(rms[coords]<=rms[node]*2**.25)
        frequency_ok = np.max(np.abs(popular[:,coords]-popular[:,node,None]),axis=0)<=.10+np.finfo(np.float64).eps
        ids = coords[rms_ok&frequency_ok&~np.isin(coords,members)]
        if not len(ids):
            return []
        pools.append(ids)
    out = set()
    for _ in range(20000):
        pick = [int(rng.choice(xs)) for xs in pools]
        if len(set(pick))==len(members):
            out.add(tuple(sorted(pick)))
        if len(out)==256:
            return sorted(out)
    return []


def coordinate(node):
    block_site,unit = divmod(node,UNITS)
    block,site = divmod(block_site,3)
    return {'block':block,'site':site,'unit':unit}


def discover(panel,split):
    selected = [q for q in panel if q['family_id'] in set(split['fit_families']) and q['frame']==split['fit_frame']]
    events, early = defaultdict(dict),defaultdict(dict)
    squares = np.zeros(FEATURES,dtype=np.float64)
    popular = np.zeros((len(ARMS),FEATURES),dtype=np.float64)
    counts = Counter()
    one_b39 = np.zeros(UNITS,dtype=np.float64)
    for q,values,a in case_fields(selected,want_a=True):
        f,arm = q['family_id'],q['arm']
        events[f][arm] = top_positive(values[1],64)
        early[f][arm] = top_positive(values[1,:38*3*UNITS],64)
        flat = a.reshape(-1)
        counts[arm] += 1
        squares += np.square(flat,dtype=np.float64)
        absolute = np.abs(a.reshape(-1,UNITS))
        k = int(np.ceil(.05*UNITS))
        # Stable ties preserve the exact quota even if a readout has equal-valued units.
        for block_site,unit_scores in enumerate(absolute):
            cut = np.partition(unit_scores,UNITS-k)[UNITS-k]
            main = np.flatnonzero(unit_scores>cut)
            ties = np.flatnonzero(unit_scores==cut)[:k-len(main)]
            popular[ARM_INDEX[arm],block_site*UNITS+np.concatenate((main,ties))] += 1
        if arm in ('recall','copy'):
            norm = np.abs(values[1]).sum(dtype=np.float64)
            if norm:
                one_b39 += values[1,-UNITS:]/norm
    if any(counts[arm]!=len(split['fit_families']) for arm in ARMS):
        raise ValueError('Unexpected training arm counts')
    popular /= np.array([counts[arm] for arm in ARMS],dtype=np.float32)[:,None]
    rms = np.sqrt(squares/sum(counts.values()))
    order = sorted(range(UNITS),key=lambda i:(-one_b39[i],i))
    rng = np.random.default_rng(SEED)
    proposed = []
    for name,rows in track_rows(events,split['fit_families']).items():
        for g in propose(rows):
            members = g['members']
            match = matched_groups(members,popular,rms,rng)
            proposed.append(g | {'id':f'{name}-{len(proposed)+1}','track':name,
                'nodes':[coordinate(i) for i in members], 'matched':match,
                'unmatched_reason':None if match else 'Could not form 256 distinct frozen frequency/RMS-matched groups.',
                'b39_baseline':[FEATURES-UNITS+i for i in order[:len(members)]]})
    earlier = {k:propose(r) for k,r in track_rows(early,split['fit_families']).items()}
    return {'groups':proposed,'early_sensitivity_discovery_only':earlier,'fit_families':split['fit_families']}


def cooccurrence(rows,groups,seed):
    if not groups:
        return {}
    members = [set(g['members']) for g in groups]
    pairsum = lambda group,data:sum((n:=len(group&row))*(n-1)//2 for row in data)
    observed = [pairsum(g,rows) for g in members]
    rng = random.Random(seed)
    swapped = [set(s) for s in rows]
    margins = Counter(x for s in rows for x in s)
    sizes = list(map(len,rows))
    null = np.empty((RESAMPLES,len(groups)),dtype=np.int32)
    trade_variable(swapped,20*len(swapped),rng)
    for j in range(RESAMPLES):
        trade_variable(swapped,5*len(swapped),rng)
        null[j] = [pairsum(g,swapped) for g in members]
    if sizes != list(map(len,swapped)) or margins != Counter(x for s in swapped for x in s):
        raise ValueError('Null shuffled the fixed margins')
    return {g['id']:{'observed':observed[i],'null_mean':float(null[:,i].mean()),
        'null_range':[int(null[:,i].min()),int(null[:,i].max())],
        'empirical_p':float((1+np.count_nonzero(null[:,i]>=observed[i]))/(RESAMPLES+1))}
        for i,g in enumerate(groups)}


def trade_variable(rows, steps, rng):
    # Intersections and differences of arm top-k sets can have unequal widths.
    for _ in range(steps):
        i,j = rng.sample(range(len(rows)),2)
        a,b = rows[i],rows[j]
        fixed = a&b
        diff = sorted(a^b)
        rng.shuffle(diff)
        width = len(a)-len(fixed)
        rows[i] = fixed.union(diff[:width])
        rows[j] = fixed.union(diff[width:])


def contrast_columns(track):
    if track=='shared':
        return [('recall','recall_match'),('copy','copy_match'),('recall','shape'),
                ('copy','shape'),('recall','foil'),('copy','foil')]
    other = 'copy' if track=='recall' else 'recall'
    return [(track,track+'_match'),(track,other)]


def evaluate(panel,split,frozen):
    groups = frozen['groups']
    if not groups:
        return [],[]
    filters = [q for q in panel if q['family_id'] in set(split['eval_families']) and q['frame']==split['eval_frame']]
    events = defaultdict(dict)
    values = defaultdict(lambda:defaultdict(dict))
    cases = []
    historical = [FEATURES-UNITS+i for i in read(HISTORICAL/'fixed-groups.json')['groups']['candidate_white']]
    for q,field,_ in case_fields(filters,want_a=False):
        f,arm = q['family_id'],q['arm']
        score = field[1]
        events[f][arm] = top_positive(score,64)
        mass = np.abs(score).sum(dtype=np.float64)
        secondary_mass = np.abs(field[0]).sum(dtype=np.float64)
        details = []
        for g in groups:
            cohort = values[g['id']][f]
            ids = g['members']
            s = float(score[ids].sum(dtype=np.float64)/mass) if mass else None
            c = float(score[np.array(g['matched'])].sum(axis=1,dtype=np.float64).mean()/mass) if mass and g['matched'] else None
            sec = float(field[0,ids].sum(dtype=np.float64)/secondary_mass) if secondary_mass else None
            cohort[arm],cohort[arm+'_match'] = s,c
            details.append({'id':g['id'],'primary':s,'matched_mean':c,'secondary':sec,
                            'b39_top_baseline':float(score[g['b39_baseline']].sum(dtype=np.float64)/mass) if mass else None})
        cases.append({'case_id':q['case_id'],'family_id':f,'arm':arm,'first_token':q['original_first'],
                      'historical_b39_white':float(score[historical].sum(dtype=np.float64)/mass) if mass else None,
                      'groups':details})
    tests = {g['id']:contrast_columns(g['track']) for g in groups}
    n_contrasts = sum(map(len,tests.values()))
    boot = np.random.default_rng(SEED)
    outcomes = []
    tracks = track_rows(events,split['eval_families'])
    for idx,(track,r) in enumerate(tracks.items()):
        part = [g for g in groups if g['track']==track]
        null = cooccurrence(r,part,SEED+idx)
        for g in part:
            key = g['id']
            comp = null[key]
            comp['corrected_p'] = min(1.,comp['empirical_p']*len(groups))
            comp['passed'] = comp['null_range'][0]!=comp['null_range'][1] and comp['observed']>comp['null_mean'] and comp['corrected_p']<=.05
            contrasts = []
            for a,b in tests[key]:
                diffs = [row[a]-row[b] for row in values[key].values() if row[a] is not None and row[b] is not None]
                lower = float(np.quantile(boot.choice(diffs,(RESAMPLES,len(diffs))).mean(axis=1),.05/n_contrasts)) if diffs else None
                contrasts.append({'arm':a,'control':b,'families':len(diffs),'mean':float(np.mean(diffs)) if diffs else None,
                                  'corrected_lower':lower,'passed':len(diffs)>=12 and lower>0})
            outcomes.append({'id':key,'track':track,'cooccurrence':comp,'source_contrasts':contrasts,
                            'passed':bool(g['matched']) and comp['passed'] and all(c['passed'] for c in contrasts)})
    return outcomes,cases


def analyse():
    frozen = read(RULES_OUT/'frozen-graph-rules.json')
    panel = lines(OUT/'questions.jsonl')
    split = frozen['split']
    path = OUT/'frozen-communities.json'
    if not path.is_file():
        save(path,discover(panel,split))
    groups = read(path)
    progress(f'Frozen {len(groups["groups"])} community candidates before reading the analysis-held families.')
    outcomes,cases = evaluate(panel,split,groups)
    adverse = [{'case_id':q['case_id'],'noun':q['noun'],'arm':q['arm'],'archived_output':q['archived_output']}
               for q in panel if not q['behavior_qualified_family']]
    save(OUT/'case_results.json',{'open_eval_rows':cases,'behavior_gate_excluded_families':adverse,
         'shape_truth_missing':[q['case_id'] for q in panel if q['arm']=='shape']})
    save(OUT/'conclusion.json',{'fitted':len(groups['groups']),'evaluated':len(outcomes),'outcomes':outcomes,
        'replicated':sum(x['passed'] for x in outcomes),'within_open_analysis_only':True,'gpu_seconds':0,
        'independent_prospective':False,'interventions':0})


def main():
    checked_dir(OUT,1024*2**20,operation='白色共归因发现与独立开题分析切分')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive)
    if not (OUT/'conclusion.json').is_file():
        analyse()
    roles = {'case_results.json':'case_results','conclusion.json':'results','questions.jsonl':'questions',
             'protocol.json':'protocol',SOURCE.name:'script','runtime.log':'log'}
    roles.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json','frozen-communities.json'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in roles.items()]})
    path = OUT/'server-receipt.json'
    receipt = read(path) if path.is_file() else archive.submit(RUN,manifest,'completed','白色同 token 开放家族共归因候选、隔离复核及对应对照。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__ == '__main__':
    main()
