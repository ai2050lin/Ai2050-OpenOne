"""Discover B39 co-attribution groups with an external colour-margin objective."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import random
import shutil
from time import monotonic

import networkx as nx
import numpy as np

from colour_community_graph import trade
from colour_community_fixed_groups import BASE, CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha, parent_receipt, read, readback, save, validate_plan
from colour_gradient_groups import SOURCE as NATIVE, OUT as HISTORICAL


OUT=BASE/'colour_recall_conditional_communities_v1'
SCRIPT=Path(__file__).resolve()
METHOD='qwen14-multicolour-within-label-pair-graph.v1'
RUN='qwen14-multicolour-within-label-pair-graph-v1'
COLORS=('black','brown','gray','green','red','white')
SEED=2026120203
RULES=dict(
    input='230 archived rows of CoDa Single training-attribution only. Restrict to the 6 colours whose prior fixed 32-unit sets exist. Within them, use the identical published odd/even noun split; train on frame 0, evaluate on unused-for-this-fit nouns and frame 1. Already open retrospective evidence. No model forward. All true/false natural answers retained.',
    nodes='Native B39 MLP units. For each row rank positive A*d(external target-colour grouped logit margin vs strongest alternative)/dA. Use top 12 with positive scores, stable ID tie break. External target enters the objective, hence no colour-from-text decoding claim.',
    discovery='Within each of six colours separately require >=3 co-occurrences and excess over product of empirical marginals >=0.5 family. Sum excess over pairs as graph weight only within the nominated colour, top 256 edges by excess, n, IDs. Louvain resolution 1, seed fixed. Consider all untrimmed 2–8 member groups plus qualifying seed pairs. Select one highest mean within-group excess per colour (tie by descending size then native IDs). Report missing candidates.',
    evaluation='Evaluate the frozen group on its target-colour evaluation families. Sum number of jointly selected member pairs. Null model exchanges binary row entries within target colour only, preserves row sizes and every unit frequency. 4999 draws, each separated by 5*N curveball trades after 20*N burn-in. Require at least 8 evaluation noun families on this colour, nondegenerate null, positive excess, raw upper-tail p times six <=.05. Other colours reported as non-admitted when small; never combine colours to increase the target n.',
    controls='A second prespecified test on the same held families measures signed group contribution as fraction of row absolute attribution. Compare mean of target families to the equal-weight mean of each other colour. Randomize held external class assignment retaining class counts for 4999 draws, adjust six tests. Since the label defines the differentiated objective, this only evaluates objective selectivity, not label inference or causal effects. Count overlap with old fixed groups descriptively.',
    gate='Require both corrected tests on the nominated colour; per-colour matched counts, degeneracy, negative results and natural behaviour must be retained. Power limited by the number of object families. Unmatched old frequency/32-member/actual-top-token tests have different hypotheses.')


def progress(line):
    print(line,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as f:
        print(line,file=f,flush=True)


def register(client):
    hits=client.request('/runs?method='+METHOD+'&limit=10')
    if hits['total']:
        raise ValueError('Exact registered method already exists')
    native=parent_receipt(client,NATIVE,('training-attribution.npz','questions.jsonl','case_results.jsonl','protocol.json'))
    fixed=parent_receipt(client,HISTORICAL,('frozen-groups.json','protocol.json'))
    if native['status']!='current_center_verified':
        raise ValueError('Missing verified original acquisition')
    anchor=BASE/'colour_community_fixed_groups_v1'
    anchor_proof=parent_receipt(client,anchor,('protocol.json',))
    witness=read(anchor/'protocol.json')['analysis']['selection']['parents'][HISTORICAL.name]
    if (anchor_proof['status']!='current_center_verified' or
        any(witness['files'].get(name)!=sha for name,sha in fixed['files'].items()) or
        witness['historical_receipt_sha256']!=fixed['historical_receipt_sha256']):
        raise ValueError('Historical split is not independently anchored by a currently verified record')
    design=dict(rules=RULES,colors=COLORS,seed=SEED,native=native,freeze=fixed,networkx=nx.__version__,
                split_witness=anchor_proof,
                curveball_code=file_sha(Path(__import__('colour_community_graph').__file__)))
    plan=read(NATIVE/'protocol.json')
    plan.update(title='六色无提示回忆的末层目标分差共归因检验',
        objective='逐色测试原生 B39 单元在互斥物名与第二问法中的超额共同入选和目标分差选择性。',
        principle='使用外部目标分差，逐色条件化原生单元频率；沿用旧家族切分，以定宽定边际置换判别。',
        hypothesis='部分小组在同色内超额共现并更支持目标色分差。',
        alternatives='常见单元、本色对竞争色梯度选择效应、小样本及对象/词面先验。',
        criteria=RULES['gate'])
    plan['analysis']=dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(design),selection=design,
                          required_artifact_roles=['protocol','results','case_results','questions','script','log','reproducibility'])
    validate_plan(plan)
    check=client.preflight(plan)
    if not any(r['run_id']==native['run_id'] and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Archive lineage mismatch')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    save(OUT/'centre-search.json',hits)
    reg=client.start(check,RUN,'analysis_only','复用同快照六色外部目标分差原场，逐色发现小组，排除边际频次解释，保留小样本。',native['run_id'])
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registered analysis differs')
    save(OUT/'registration.json',reg)


def tops(row):
    ranked=np.argsort(-row,kind='stable')[:12]
    return {int(i) for i in ranked if row[i]>0}


def select(events):
    n=len(events)
    marg=Counter(u for e in events for u in e)
    joint=Counter(p for e in events for p in combinations(sorted(e),2))
    edges=sorted(((a,b,k,k-marg[a]*marg[b]/n) for (a,b),k in joint.items()
                  if k>=3 and k-marg[a]*marg[b]/n>=.5),key=lambda e:(-e[3],-e[2],e[0],e[1]))[:256]
    if not edges:
        return [],0
    graph=nx.Graph()
    graph.add_weighted_edges_from((a,b,gain) for a,b,k,gain in edges)
    groups=[sorted(g) for g in nx.community.louvain_communities(graph,resolution=1,seed=SEED) if 2<=len(g)<=8]
    groups.extend([[a,b] for a,b,_,_ in edges])
    def rank(group):
        pairs=list(combinations(group,2))
        mean=sum(graph[a][b]['weight'] for a,b in pairs if graph.has_edge(a,b))/len(pairs)
        return -mean,-len(group),group
    return min(groups,key=rank),len(edges)


def evaluate():
    historic=read(HISTORICAL/'frozen-groups.json')
    with np.load(NATIVE/'training-attribution.npz',allow_pickle=False) as data:
        ids=data['ids'].tolist()
        score=data['scores'].astype(np.float64)
    if len(set(ids))!=230 or score.shape!=(230,17408) or not np.isfinite(score).all():
        raise ValueError('Archived native array identity mismatch')
    positions={key:i for i,key in enumerate(ids)}
    def filtered(path):
        with path.open(encoding='utf-8-sig') as stream:
            return {r['case_id']:r for line in stream if line.strip() and (r:=json.loads(line))['case_id'] in positions}
    questions=filtered(NATIVE/'questions.jsonl')
    measured=filtered(NATIVE/'case_results.jsonl')
    if set(questions)!=set(ids) or set(measured)!=set(ids):
        raise ValueError('Question identity mismatch')
    index={(q['noun'].strip().casefold(),q['frame']):positions[k] for k,q in questions.items()}
    split=historic['splits']
    def indices(color,section,frame):
        out=[index[n,frame] for n in split[color][section]]
        if any(questions[ids[i]]['expected']!=color or questions[ids[i]]['split']!='train' for i in out):
            raise ValueError('Colour or exposure mismatch')
        return out
    fit={c:indices(c,'fit',0) for c in COLORS}
    held={c:indices(c,'holdout',1) for c in COLORS}
    fitnames={questions[ids[i]]['noun'].casefold() for rows in fit.values() for i in rows}
    heldnames={questions[ids[i]]['noun'].casefold() for rows in held.values() for i in rows}
    if fitnames&heldnames or len(fitnames)!=sum(map(len,fit.values())) or len(heldnames)!=sum(map(len,held.values())):
        raise ValueError('Noun split overlaps or repeats')
    fz=OUT/'frozen-groups.json'
    if not fz.exists():
        groups={}
        for color,idx in fit.items():
            g,nedges=select([tops(score[i]) for i in idx])
            groups[color]=dict(members=g,edges=nedges,n_fit=len(idx),fit_cases=[ids[i] for i in idx],
                               overlap_historical=len(set(g)&set(historic['candidates'][color])))
        save(fz,groups)
    frozen=read(fz)
    progress(f'Locked {sum(bool(g["members"]) for g in frozen.values())} groups; scoring {len(heldnames)} open, disjoint evaluation nouns.')
    panel=[i for c in COLORS for i in held[c]]
    events={i:tops(score[i]) for i in panel}
    actual=np.array([COLORS.index(questions[ids[i]]['expected']) for i in panel])
    rng=np.random.default_rng(SEED)
    permutations=np.argsort(rng.random((4999,len(panel))),axis=1)
    norms=np.abs(score[panel]).sum(axis=1)
    if np.any(norms==0):
        raise ValueError('Missing signed attribution normalization')
    all_results={}
    rows=[]
    t0=monotonic()
    for j,color in enumerate(COLORS):
        group=set(frozen[color]['members'])
        positive=[set(events[i]) for i in held[color]]
        extra=dict(n_eval=len(positive),members=sorted(group),enough_families=len(positive)>=8)
        if not group:
            all_results[color]=extra|dict(passed=False,reason='no discovery edge')
            continue
        def statistic(rows):
            return sum((k:=len(group&e))*(k-1)//2 for e in rows)
        observed=statistic(positive)
        sizes=list(map(len,positive))
        margins=Counter(u for e in positive for u in e)
        rr=random.Random(SEED+j)
        trade(positive,20*len(positive),rr)
        null=[]
        for _ in range(4999):
            trade(positive,5*len(positive),rr)
            null.append(statistic(positive))
        if list(map(len,positive))!=sizes or Counter(u for e in positive for u in e)!=margins:
            raise ValueError('Fixed marginals violated')
        null=np.asarray(null)
        assoc_p=min(1.,6*(1+np.count_nonzero(null>=observed))/5000)
        contributions=score[np.ix_(panel,sorted(group))].sum(axis=1)/norms
        def specificity(v):
            means=np.stack([v[...,actual==k].mean(axis=-1) for k in range(len(COLORS))],axis=-1)
            return means[...,j]-np.delete(means,j,axis=-1).mean(axis=-1)
        spec=float(specificity(contributions))
        spec_p=min(1.,6*(1+np.count_nonzero(specificity(contributions[permutations])>=spec))/5000)
        all_results[color]=extra|dict(observed=observed,conditional_null=float(null.mean()),
            null_range=[int(null.min()),int(null.max())],p_pairs_adjusted=assoc_p,share_enrichment=spec,
            p_share_adjusted=spec_p,passed=bool(len(positive)>=8 and null.min()!=null.max() and
                observed>null.mean() and assoc_p<=.05 and spec>0 and spec_p<=.05))
        for pos,i in enumerate(panel):
            q=questions[ids[i]]
            rows.append(dict(group=color,case_id=ids[i],family=q['noun'],expected=q['expected'],actual=measured[ids[i]]['output'],
                             matched=sorted(events[i]&group),signed_share=contributions[pos]))
        elapsed=monotonic()-t0
        progress(f'{color}: {j+1}/6 colours; elapsed {elapsed:.1f}s, ETA {elapsed*(5-j)/(j+1):.1f}s')
    with (OUT/'questions.jsonl').open('w',encoding='utf-8') as f:
        for idx in sorted({i for c in COLORS for i in (fit[c]+held[c])}):
            print(json.dumps(questions[ids[idx]],ensure_ascii=False),file=f)
    with (OUT/'case_results.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:
            print(json.dumps(r,ensure_ascii=False),file=f)
    save(OUT/'conclusion.json',dict(fit_families=len(fitnames),evaluation_families=len(heldnames),
        proposed=sum(bool(g['members']) for g in frozen.values()),passed=sum(g['passed'] for g in all_results.values()),
        colors=all_results,independent_blind=False,new_GPU=0))


def main():
    checked_dir(OUT,128*2**20,operation='六色 B39 条件共归因复用')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        register(client)
    if file_sha(SCRIPT)!=read(OUT/'protocol.json')['analysis']['code_sha256']:
        raise ValueError('Registered code differs')
    if not (OUT/'conclusion.json').exists():
        evaluate()
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    shutil.copyfile(HISTORICAL/'frozen-groups.json',OUT/'historical-family-split-and-groups.json')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log',
           'protocol.json':'protocol',SCRIPT.name:'script'}
    roles.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json','frozen-groups.json','historical-family-split-and-groups.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','六色条件共归因的逐色候选、可辨识性、留出及负结果。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
