"""Discover cross-block MLP groups for white vs gray record copying on open families."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import shutil
from time import monotonic

import networkx as nx
import numpy as np
from scipy.stats import binomtest

from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    parent_receipt, read, readback, save, validate_plan,
)
from white_source_shape_community_preregister import OUT as SPLITS
from white_source_shape_field_discovery import OUT as FIELDS
from white_source_shape_field_calibration import OUT as PILOT
from white_source_shape_field_calibration_v2 import OUT as STABLE
from white_source_shape_field_preflight import lines


OUT = FIELDS.parent / 'colour_card_paired_communities_v1'
SCRIPT = Path(__file__).resolve()
RUN = 'qwen14-colour-card-paired-communities-v1'
METHOD = 'colour-card-cross-layer-actual-token-paired.v1'
WIDTH = 17408
SEED = 20261202
ARMS = ('copy', 'foil')
LABEL = {'copy': 'white', 'foil': 'gray'}
RULES = {
    'split': 'Use only the 30 existing behavior-qualified fit families. Order by SHA256 digest of [seed, family]; alternating 15 fit on frame 0 and 15 evaluation on frame 1. Inputs are open. Do not use the 16 families reserved for the parent study.',
    'scope': 'Answer-prefix final position, blocks 0–39. Only the two record-copy conditions for nomination. Within each pair require same noun, token geometry and a single differing input ID; both observed whole answers and first IDs must match the frozen white/gray copy conditions.',
    'event': 'Per layer, five units with largest absolute local attribution to actual log probability (ties by native ID); keep strictly nonzero and require signed white-minus-gray attribution in the direction of the copied colour. A node is layer and native unit.',
    'graph': 'For each colour, include nodes appearing in at least 5 fit families and at least 3 more families than in the opposite copy condition. Link distinct blocks with at least 4 joint fit families and excess joint count above the product of marginals by at least 1. Weight by excess. Keep top 512 edges by excess, count and IDs. Run Louvain at resolution 1, fixed seed. Carry up to 2 untrimmed groups of 2–12 by mean pairwise excess. A separate descriptive recurrence baseline takes up to 6 nodes, one per block, ranked by on-minus-off, on count, then ID. It never counts as a community.',
    'evaluation': 'Estimate a standardized nearest-centroid classifier from native activations A in fit copy pairs. Classify each held example without scores, targets or gradients; also report paired order. Assess conditional co-recruitment via 4999 independent row permutations within block and target condition, retaining all unit margins and all same-block correlations. Family-level exact sign test tests event-fraction advantage for target vs the other arm, ties excluded. Raw-label discrimination uses an exact sign test on paired held score differences. Require nondegenerate null, positive excess, positive median event difference, >=12 complete pairs, and all three one-sided p values <=.05 after Bonferroni over all graph groups and endpoints. Baseline descriptive only.',
    'controls': 'Report the native activation classifier on recall-white and shape for the same held families. The literal record word perfectly distinguishes the two copy conditions by construction. Shape correctness unknown. A joint association can reflect copying, the colour string, or generic output selection. No causal interpretation.',
}


def log(msg):
    print(msg, flush=True)
    with (OUT / 'runtime.log').open('a', encoding='utf-8') as stream:
        print(msg, file=stream, flush=True)


def register(client):
    hits = {}
    for method in (METHOD, 'qwen14-white-source-shape-community-discovery.v1',
                   'qwen14-white-source-shape-community-preregister.v1'):
        resp = client.request('/runs?method=' + method + '&limit=100')
        hits[method] = [x['id'] for x in resp['items']]
    if hits[METHOD]:
        raise ValueError('Existing exact study; resume from its registration')
    shards = sorted({r['artifact'] for r in read(FIELDS / 'case_results.json') if 'artifact' in r})
    proof = {
        'fields': parent_receipt(client, FIELDS, ('questions.jsonl','case_results.json','conclusion.json','protocol.json',*shards)),
        'pilot': parent_receipt(client, PILOT, ('native-00.npz',)),
        'stable': parent_receipt(client, STABLE, ('native-attribution-v2.npz',)),
        'split': parent_receipt(client, SPLITS, ('frozen-graph-rules.json','conclusion.json')),
    }
    if not all(v['status'] == 'current_center_verified' for v in proof.values()):
        raise ValueError('Parent failed current server verification or local content verification')
    if not read(FIELDS/'conclusion.json')['passed']:
        raise ValueError('Incomplete native capture')
    split = read(SPLITS/'frozen-graph-rules.json')['split']
    families = sorted(split['fit_families'], key=lambda f: digest([SEED,f]))
    if len(set(families)) != 30 or set(families) & set(split['eval_families']):
        raise ValueError('Invalid family split')
    design = dict(rules=RULES, seed=SEED, fit=families[::2], evaluate=families[1::2],
                  source_receipts=proof, networkx=nx.__version__, numpy=np.__version__)
    panel = [q for q in lines(FIELDS/'questions.jsonl')
             if (q['family_id'] in design['fit'] and q['frame']==0 and q['arm'] in ARMS)
             or (q['family_id'] in design['evaluate'] and q['frame']==1)]
    if len(panel)!=90 or len({q['case_id'] for q in panel})!=90:
        raise ValueError('Expected 30 discovery rows and 60 evaluation rows')
    indexed = {(q['family_id'],q['arm']):q for q in panel}
    for f in families:
        w,g = (indexed[f,a] for a in ARMS)
        if (w['noun']!=g['noun'] or w['token_sites']!=g['token_sites'] or
                len(w['input_ids'])!=len(g['input_ids']) or
                sum(x!=y for x,y in zip(w['input_ids'],g['input_ids']))!=1 or
                any(q['archived_output']!=LABEL[q['arm']] or not q['behavior_qualified_family'] for q in (w,g))):
            raise ValueError('Unexpected copy pair')
    if any(len({q['original_first'] for q in panel if q['arm']==a})!=1 for a in ARMS):
        raise ValueError('Within-colour first-token identity differs')
    plan = read(FIELDS/'protocol.json')
    plan.update(title='白灰档案单词替换的跨层神经元社区及原生活动预测',
                objective='检验两种显式颜色的成对条件中，跨层单元是否稳定超额共归因并以原激活区分未参与拟合的物名。',
                principle='实际首词梯度排序、白灰分差定向，成对材料、层内保边际置换和独立问法原生激活分类。',
                hypothesis='冻结的小组对其目标色的超额共归因和原生响应可在互斥物名的第二问法重现。',
                alternatives='频繁单元、词面复制、通用输出选择、层内相关或位置效应。',
                criteria=RULES['evaluation'])
    plan['analysis'] = dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),
        scoring_sha256=digest(design),selection=design,
        required_artifact_roles=['protocol','questions','script','log','case_results','results','reproducibility'])
    validate_plan(plan)
    check = client.preflight(plan)
    parent = proof['fields']['run_id']
    if not any(row['run_id']==parent and 'same_acquisition_key' in row['reasons'] for row in check['matches']):
        raise ValueError('Acquisition lineage mismatch')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    save(OUT/'centre-search.json',hits)
    with (OUT/'questions.jsonl').open('w',encoding='utf-8') as stream:
        for q in panel:
            print(json.dumps(q,ensure_ascii=False),file=stream)
    reg = client.start(check,RUN,'analysis_only','复用完整原场，在原开放拟合家族内检验档案白灰词替换；不读取主研究的 16 个评估家族。',parent)
    if reg['plan_sha'] != digest(plan):
        raise ValueError('Registered plan identity mismatch')
    save(OUT/'registration.json',reg)


def read_rows(panel, fitted=None):
    """Only index the requested prompts, and only the last causal position."""
    by_id = {q['case_id']:q for q in panel}
    files = defaultdict(list)
    for row in read(FIELDS/'case_results.json'):
        if row['case_id'] not in by_id:
            continue
        if 'artifact' in row:
            score_path = raw_path = FIELDS/row['artifact']
        else:
            score_path = STABLE/row['parent_attribution']['name']
            raw_path = PILOT/row['parent_native_values']['name']
        files[score_path,raw_path].append(row)
    result = {}
    started = monotonic()
    for (score_path,raw_path),records in files.items():
        with np.load(score_path,allow_pickle=False) as archive:
            ids = archive['ids'].tolist()
            scores = archive['attribution']
        with np.load(raw_path,allow_pickle=False) as archive:
            if archive['ids'].tolist()!=ids:
                raise ValueError('Mismatched raw and gradient indices')
            native = archive['a']
        for row in records:
            i = row['artifact_row']
            q = by_id[row['case_id']]
            if ids[i]!=q['case_id'] or q['token_sites'][-1]!=len(q['input_ids'])-1:
                raise ValueError('Case or position mismatch')
            first,margin = scores[i,:,:,2,:]
            a = (native[i,:,2,:].astype(np.uint32)<<16).view(np.float32).ravel()
            if not all(np.isfinite(z).all() for z in (first,margin,a)):
                raise ValueError('Nonfinite field')
            events = set()
            if q['arm'] in ARMS:
                direction = 1 if q['arm']=='copy' else -1
                for b in range(40):
                    absolute = np.abs(first[b])
                    cut = np.partition(absolute,-5)[-5]
                    higher = np.flatnonzero(absolute>cut)
                    ties = np.flatnonzero(absolute==cut)[:5-len(higher)]
                    events.update(b*WIDTH+int(u) for u in np.concatenate((higher,ties))
                                  if absolute[u]>0 and direction*margin[b,u]>0)
            result[q['family_id'],q['arm']] = (events,a if fitted is None else a[fitted])
        elapsed = monotonic()-started
        log(f'Field rows {len(result)}/{len(panel)}, elapsed {elapsed:.1f}s, ETA {elapsed*(len(panel)-len(result))/len(result):.1f}s')
        del scores,native
    if len(result)!=len(panel):
        raise ValueError('Missing condition')
    return result


def nominate(data,families,arm):
    other = next(a for a in ARMS if a!=arm)
    on = [data[f,arm][0] for f in families]
    marginal = Counter(u for row in on for u in row)
    off = Counter(u for f in families for u in data[f,other][0])
    nodes = {u for u,n in marginal.items() if n>=5 and n-off[u]>=3}
    joints = Counter(pair for row in on for pair in combinations(sorted(row&nodes),2)
                     if pair[0]//WIDTH != pair[1]//WIDTH)
    edges = [(u,v,n,n-marginal[u]*marginal[v]/len(on)) for (u,v),n in joints.items()
             if n>=4 and n-marginal[u]*marginal[v]/len(on)>=1]
    edges.sort(key=lambda e:(-e[3],-e[2],e[0],e[1]))
    graph = nx.Graph()
    graph.add_weighted_edges_from((u,v,w) for u,v,_,w in edges[:512])
    groups = []
    if graph.number_of_edges():
        for group in nx.community.louvain_communities(graph,seed=SEED,resolution=1):
            members = sorted(group)
            if 2<=len(members)<=12 and len({u//WIDTH for u in members})>=2:
                pairs = list(combinations(members,2))
                weight = sum(graph[u][v]['weight'] for u,v in pairs if graph.has_edge(u,v))/len(pairs)
                groups.append(dict(kind='community',members=members,density=weight))
    groups.sort(key=lambda g:(-g['density'],g['members']))
    groups = groups[:2]
    blocks = {}
    for u in sorted(nodes,key=lambda u:(off[u]-marginal[u],-marginal[u],u)):
        blocks.setdefault(u//WIDTH,u)
    if blocks:
        groups.append(dict(kind='recurrence_baseline',members=list(blocks.values())[:6]))
    for i,g in enumerate(groups):
        members = g['members']
        w,y = [np.stack([data[f,a][1][members] for f in families]).astype(float) for a in ARMS]
        scale = np.vstack((w,y)).std(axis=0)
        coeff = np.divide(w.mean(0)-y.mean(0),scale**2,out=np.zeros_like(scale),where=scale>0)
        g.update(id=f'{LABEL[arm]}-{i+1}',arm=arm,locations=[divmod(u,WIDTH) for u in members],
                 decoder_white=coeff.tolist(),intercept=float(-.5*(w.mean(0)+y.mean(0))@coeff),
                 fit_margins=[[marginal[u],off[u]] for u in members])
    return groups,dict(nodes=len(nodes),edges=len(edges))


def signtest(values):
    d = np.asarray(values)
    n = int(np.count_nonzero(d))
    return float(binomtest(int((d>0).sum()),n,.5,alternative='greater').pvalue) if n else 1.


def evaluate(group, data, families, order):
    members = group['members']
    cols = [order[u] for u in members]
    coef = np.array(group['decoder_white'])
    arm = group['arm']
    other = next(a for a in ARMS if a!=arm)
    rows = []
    events = []
    support_diff = []
    decoded_diff = []
    for f in families:
        values = {a:float(data[f,a][1][cols]@coef+group['intercept']) for a in (*ARMS,'recall','shape')}
        hit = [u in data[f,arm][0] for u in members]
        events.append(hit)
        support_diff.append(sum(hit)-sum(u in data[f,other][0] for u in members))
        decoded_diff.append(values['copy']-values['foil'])
        rows.append(dict(family=f,group=group['id'],events_on=sum(hit),events_off=sum(hit)-support_diff[-1],
                         decoder_white_scores=values))
    events = np.array(events,dtype=np.int16)
    block_counts = np.stack([events[:,[u//WIDTH==b for u in members]].sum(1)
                             for b in sorted({u//WIDTH for u in members})])
    def pairs(a):
        return ((a.sum(0)**2-(a**2).sum(0))//2).sum(-1)
    observed = int(pairs(block_counts))
    rng = np.random.default_rng(SEED)
    shuffled = np.stack([counts[np.argsort(rng.random((4999,len(families))),axis=1)] for counts in block_counts])
    null = pairs(shuffled)
    p = float((1+np.count_nonzero(null>=observed))/5000)
    result = dict(id=group['id'],kind=group['kind'],arm=arm,n=len(families),observed_cross_pairs=observed,
        null_mean=float(null.mean()),null_range=[int(null.min()),int(null.max())],p_cooccur=p,
        median_event_difference=float(np.median(support_diff)),p_events=signtest(support_diff),
        paired_white_score_higher=int((np.array(decoded_diff)>0).sum()),p_decode=signtest(decoded_diff),
        single_correct=sum((r['decoder_white_scores']['copy']>0)+(r['decoder_white_scores']['foil']<0) for r in rows),
        recall_read_white=sum(r['decoder_white_scores']['recall']>0 for r in rows),
        shape_read_white=sum(r['decoder_white_scores']['shape']>0 for r in rows))
    return result,rows


def run():
    checked_dir(OUT,2*2**30,operation='开放发现材料的白灰跨层社区分析')
    client,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        register(client)
    plan = read(OUT/'protocol.json')
    if (file_sha(SCRIPT)!=plan['analysis']['code_sha256'] or
        digest(plan)!=read(OUT/'registration.json')['plan_sha']):
        raise ValueError('Frozen analysis code or registration differs')
    design = plan['analysis']['selection']
    panel = lines(OUT/'questions.jsonl')
    frozen = OUT/'frozen-groups.json'
    if not frozen.exists():
        fit = read_rows([q for q in panel if q['family_id'] in design['fit']])
        groups,graphs = [],{}
        for arm in ARMS:
            collection,graphs[arm] = nominate(fit,design['fit'],arm)
            groups.extend(collection)
        save(frozen,dict(groups=groups,graphs=graphs))
        del fit
    locked = read(frozen)
    groups = locked['groups']
    graph_n = sum(g['kind']=='community' for g in groups)
    if not (OUT/'conclusion.json').exists():
        log(f'Frozen {graph_n} graph groups. Opening disjoint evaluation cells.')
        members = sorted({u for g in groups for u in g['members']})
        order = {u:i for i,u in enumerate(members)}
        held = read_rows([q for q in panel if q['family_id'] in design['evaluate']], np.array(members,dtype=int))
        results,rows = [],[]
        for g in groups:
            result,evidence = evaluate(g,held,design['evaluate'],order)
            maximum_p = max(result[k] for k in ('p_cooccur','p_events','p_decode'))
            result['adjusted_max_p'] = min(1.,maximum_p*graph_n*3) if g['kind']=='community' else None
            result['passed'] = bool(g['kind']=='community' and result['adjusted_max_p']<=.05 and
                result['median_event_difference']>0 and result['observed_cross_pairs']>result['null_mean']
                and result['null_range'][0]!=result['null_range'][1] and result['n']>=12)
            results.append(result)
            rows.extend(evidence)
        with (OUT/'case_results.jsonl').open('w',encoding='utf-8') as stream:
            for row in rows:
                print(json.dumps(row,ensure_ascii=False),file=stream)
        save(OUT/'conclusion.json',dict(communities=graph_n,certified_associations=sum(r['passed'] for r in results),
            native_interventions=0,parents_direct_wan_readback_pending_at_registration=not (FIELDS/'readback.json').exists(),
            fit_families=15,evaluation_families=15,held_rows=60,results=results,graphs=locked['graphs']))
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'protocol.json':'protocol',SCRIPT.name:'script','runtime.log':'log'}
    roles.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json','frozen-groups.json'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[dict(path=k,role=v,retention='core') for k,v in roles.items()]})
    receipt = read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(
        RUN,manifest,'completed','白灰档案成对复制的跨层共归因、留出物名检验及原生激活分类。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private receipt',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    run()
