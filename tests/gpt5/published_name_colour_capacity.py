"""Assess incremental support from the published English name-only colour norms."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode

from frozen_request_capacity import (
    D as BASE, ENTRY as PREVIOUS, MODEL, REF, ORIG, TRAIN, TRANSFER, CUES, WN_SHA, WORDNET,
    Client, checked_dir, file_sha, read, save, lines, write_lines, validate_plan, digest,
    model_records, name_key, taxonomy, graph_families, candidate_tokens, match_rows,
)

ENTRY = Path(__file__).resolve()
D = BASE.parent/'published_name_colour_capacity_v1'
METHOD = 'published-name-only-colour-increment.v1'
TITLE = '公开逐物英文字词典型色能为冻结预测器增加多少物对'
WHY = '第一次提取 Perry 与 Saffran 表 2 的英文物名自由答色，用已归档匹配图检验新增覆盖。保留其他两项研究的材料缺失和口径差异。'
PERRY = 'https://onlinelibrary.wiley.com/doi/10.1111/cogs.12370'
LLOYD = 'https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.00644/full'
GERMAN = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10960311/'
# Table 2 values are rounded percentages in print, not the unpublished response histogram.
NORMS = [
    ('cow','black and white',81,None), ('pig','light pink',100,'pink'),
    ('lion','golden brown',100,'brown'), ('elephant','gray',100,'gray'),
    ('strawberry','red',100,'red'), ('peas','green',100,'green'),
    ('monkey','brown',86,'brown'), ('duck','yellow',29,'yellow'),
    ('frog','green',95,'green'), ('zebra','black and white',100,None),
    ('banana','yellow',100,'yellow'), ('grapes','purple',76,'purple'),
]
RULES = dict(
    goal='Test incremental strict pair capacity on top of the verified 3270 graph; use original 36-pair minimum, acquisition layout, taxonomy, cue exclusions and exposure checks.',
    reference='Use Perry & Saffran Table 2 name-only participant agreement. Retain authors’ labels and rounded percentages and do not infer participant-by-participant responses. Map only light pink to pink and golden brown to brown. Record both multi-colour rows ineligible, and exclude shares under .70. For single-colour prompts treat support >=.70 as sufficient for optimistic source-specific eligibility only under exclusive primary-response coding: lower bound on lead is 2p-1, above the required .20 with conservative rounding; counts of competing colours and agreement by alternative sense are unavailable. If exact item is already admissible, a duplicate adds provenance only.',
    old='Reuse all frozen 3270 rows, components and edges without recertifying the 623 references. Attach the 12 proposed rows through old taxonomic keys, identities and previously exposed families. Do not add old excluded rows with revised labels unless a new source actually qualifies. Keep aliases and first sense merges conservative; retain marks for historical prompts and exact sequences in open verified parents.',
    primary='Compute maximum family-disjoint matching before and after adding new qualified rows using exact same noun lexfile, final position and final token. Keep legacy family links after extension. Independently check integer program and maximum gain among a clearly identified optimistic admission set.',
    scope='CPU materials only. Original external 24 pairs and 18 discrepancy families remain separate. Do not admit alternate-language forced choice, picture appearance, overall average agreement, assigned stimulus colour or aggregate word association as free typical-colour votes.',
)


def freeze(token):
    if (D/'registration.json').exists():
        return print(read(D/'registration.json')['id'],flush=True)
    checked_dir(D,2**30,operation=TITLE)
    client = Client(token_file=token)
    searches = []
    for field,query in [('method',METHOD),('q','10.1111/cogs.12370'),('q','Perry Saffran'),('q','10.3389/fpsyg.2014.00644'),('q','典型色调查')]:
        result = client.request('/runs?'+urlencode({field:query,'limit':100}))
        searches.append(dict(field=field,query=query,total=result['total'],
                             runs=[(r['id'],r['plan']['title']) for r in result['items']]))
    assert searches[0]['total']==0
    original = read(BASE/'closeout.json')
    receipt = client.request('/runs/'+original['run']+'/receipt?verify=true')
    assert receipt['receipt_sha256']==original['receipt'] and receipt['readback_verified'] and not receipt['missing_core_roles']
    keep=('case_results.jsonl','families.json','pairs.json','conclusion.json','freeze.json','source.json',
          'new-source-leads.json','test.py')
    hashes = {a['name']:a['sha256'] for a in receipt['artifacts']}
    assert all(hashes[n]==file_sha(BASE/n) for n in keep)
    source = read(BASE/'source.json')
    upstream = {}
    for folder in (ORIG,TRAIN,TRANSFER):
        row = source['parents'][folder.name]
        rec = client.request('/runs/'+row['run']+'/receipt?verify=true')
        assert rec['receipt_sha256']==row['receipt'] and rec['readback_verified'] and not rec['missing_core_roles']
        assert row['files']['questions.jsonl']==file_sha(folder/'questions.jsonl')
        upstream[folder.name] = row
    save(D/'history.json',dict(queries=searches,increment=WHY,parent=original,files={n:hashes[n] for n in keep},
          model_question_sources=upstream))
    rows = []
    for name,raw,pct,hue in NORMS:
        rows.append(dict(case_id='perry-table2:'+name,id=name,name=name,noun=name,reference=raw,reported_pct=pct,
                       hue=hue,participant_panel=21,url=PERRY,table=2))
    write_lines(D/'questions.jsonl',rows)
    code = file_sha(ENTRY)
    material = file_sha(D/'questions.jsonl')
    parent = read(BASE/'protocol.json')
    hashes = {
        PREVIOUS.name:file_sha(PREVIOUS),
        'wordnet.zip':WN_SHA,
        **source['tokenizer'],
    }
    save(D/'freeze.json',dict(rules=RULES,history=file_sha(D/'history.json'),inputs=material,
                             dependencies=hashes,minimum=read(BASE/'freeze.json')['power']['required']))
    plan = parent | dict(title=TITLE,objective=WHY,principle=RULES['primary'],
        hypothesis='新增逐物无提示英文字词调查能在已冻结图上补齐 36 个匹配物对。',
        alternatives='名称已见、旧家族、色词线索、低同意、双色、同类位置失配及人类参照条件不同。',
        criteria=RULES['scope'],entrypoint_sha256=code,execution_args=['count'],
        dataset=parent['dataset'] | dict(id=METHOD,revision=material,content_sha256=material,
            questions_file_sha256=material,split_manifest_sha256=digest([r['case_id'] for r in rows]),case_count=len(rows),
            exposure='Published English name-only panel, checked against prior open model prompt metadata only.'),
        acquisition=parent['acquisition'] | dict(model_id='Published English name-only panel and frozen WordNet 3.0 (CPU)',
            model_snapshot=digest([PERRY,material,'Table 2']),generation={'model_forward':False},
            questions_file_sha256=material,inputs_sha256=digest([material,WN_SHA]),entrypoint_sha256=code,code_sha256=code),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=code,
                      selection=dict(rules=RULES,freeze=file_sha(D/'freeze.json'),parent_run=original['run']),
                      required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(D/'protocol.json',plan)
    pf = client.preflight(plan)
    save(D/'preflight.json',pf)
    assert not any(set(x['reasons']) & {'same_acquisition_key','same_analysis_key'} for x in pf['matches'])
    registration = client.start(pf,'perry-colour-'+digest(plan)[:18],'new_acquisition',WHY)
    save(D/'registration.json',registration)
    shutil.copyfile(ENTRY,D/'test.py')
    print(registration['id'],flush=True)


def append_graph(new, old, components, original, history_families):
    """Extend the previously certified components using only the added name rows."""
    import networkx as nx
    previous_by_key = defaultdict(set)
    previous_by_historic_name = defaultdict(set)
    for row in old:
        for key in row['keys']:
            previous_by_key[tuple(key)].add(row['family'])
    for component in components:
        for name in component['historical_names']:
            previous_by_historic_name[name].add(component['id'])
    subset, _ = graph_families(new,original,history_families,taxonomy())
    graph = nx.Graph()
    for row in new:
        case = row['case_id']
        local_family, historical_names = subset[case]
        graph.add_edge(('case',case),('local',local_family))
        groups = set()
        for key in row['keys']:
            groups.update(previous_by_key[tuple(key)])
        for name in historical_names:
            groups.update(previous_by_historic_name[name])
        graph.add_edges_from((('case',case),('old',group)) for group in groups)

    map_case = {}
    map_old = {}
    history = {c['id']:c['historical_names'] for c in components}
    for component in nx.connected_components(graph):
        cases = sorted(name for kind,name in component if kind=='case')
        prior = sorted(name for kind,name in component if kind=='old')
        extended = prior[0] if prior else digest(['published-name-only',cases])[:16]
        overlaps = sorted(set(n for group in prior for n in history[group]) |
                          set(n for case in cases for n in subset[case][1]))
        for p in prior:
            map_old[p] = (extended,overlaps)
        for case in cases:
            map_case[case] = (extended,overlaps,prior)
    return map_case, map_old


def count():
    from transformers import AutoTokenizer
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    p = read(D/'protocol.json')
    assert read(D/'registration.json')['state']=='running'
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(p)==read(D/'preflight.json')['plan_sha256']
    assert file_sha(D/'freeze.json')==p['analysis']['selection']['freeze']
    frozen = read(D/'freeze.json')
    assert frozen['history']==file_sha(D/'history.json') and frozen['inputs']==file_sha(D/'questions.jsonl')
    archived = read(D/'history.json')
    assert all(h==file_sha(BASE/n) for n,h in archived['files'].items())
    assert all(r['files']['questions.jsonl']==file_sha(BASE.parent/f/'questions.jsonl') for f,r in archived['model_question_sources'].items())
    dependencies = frozen['dependencies']
    assert file_sha(PREVIOUS)==dependencies[PREVIOUS.name] and file_sha(WORDNET/'wordnet.zip')==dependencies['wordnet.zip']
    assert all(file_sha(MODEL/name)==dependencies[name] for name in read(BASE/'source.json')['tokenizer'])
    old = lines(BASE/'case_results.jsonl')
    components = read(BASE/'families.json')
    prior = read(BASE/'conclusion.json')
    matching_before = read(BASE/'pairs.json')
    assert len(matching_before['pairs'])==prior['maximum_pairs']==32 and frozen['minimum']==prior['min_pairs']==36
    new = [dict(row,human=[],output=None,model_measured=False) for row in lines(D/'questions.jsonl')]
    assert len(new)==12
    known,original,open_families = model_records()
    tokens = defaultdict(list)
    names = defaultdict(list)
    for folder,rows in known.items():
        for q in rows:
            names[name_key(q['noun'])].append([folder,q['case_id']])
            if q.get('input_ids'):
                tokens[tuple(q['input_ids'])].append([folder,q['case_id']])
    family_new,family_old = append_graph(new,old,components,original,open_families)
    known_material = defaultdict(list)
    for old_row in old:
        known_material[name_key(old_row['name'])].append(old_row)
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qualified = []
    admitted_from_source = 0
    identities = defaultdict(list)
    for r in old:
        if not r['exclusions']:
            for field,value in r['keys']:
                if field in ('identity','sense'):
                    identities[field,value].append(r['name'])
    for row in new:
        noun = row['name']
        nominations = set()
        for field,value in row['keys']:
            if field in ('identity','sense'):
                nominations.update(identities[field,value])
        row['family'],row['historical_family_members'],row['old_components'] = family_new[row['case_id']]
        row['survey_name_overlap'] = [dict(name=r['name'],hue=r['human_mode'],exclusions=r['exclusions'])
                                      for r in known_material[name_key(noun)]]
        row['other_prompts'] = names[name_key(noun)]
        row['admissible_existing_identity'] = sorted(nominations)
        row['lead_lower_if_exclusive'] = round(2*min(1.,(row['reported_pct']-.5)/100)-1,5)
        source_problems = []
        if row['hue'] is None:
            source_problems.append('研究报告的是两个并列基本色')
        if row['reported_pct'] < 70:
            source_problems.append('人类物名答色比例低于 70%')
        if not source_problems:
            admitted_from_source += 1
        reasons = list(source_problems)
        safe = re.fullmatch('[a-z]+(?:[ -][a-z]+)*',noun) and not any(c in noun for c in CUES)
        if not safe:
            reasons.append('物名含颜色线索或拼写不符')
        if row['category'] is None:
            reasons.append('无可复核 WordNet 类别')
        if row['historical_family_members']:
            reasons.append('物名家族与原发现或复核相连')
        if nominations:
            reasons.append('既有合格名单已包含同一身份')
        if safe:
            proposed,diff,valid = candidate_tokens(tokenizer,noun)
            exact = {a:tokens[tuple(v['input_ids'])] for a,v in proposed.items()}
            row.update(proposed=proposed,request_token_changes=diff,exact=exact)
            if not valid: reasons.append('原两臂分词或输入长度未过门')
            if any(exact.values()): reasons.append('已有相同完整输入')
        row.update(exclusions=reasons,source_exclusions=source_problems,
                   missing='无，本轮只核对公开典型色参照和题面分词，未运行模型。')
        if not reasons:
            qualified.append(row)
    eligible_old = []
    for row in old:
        if row['exclusions']:
            continue
        family,historical = family_old.get(row['family'],(row['family'],[]))
        if not historical:
            eligible_old.append(row | dict(family=family))
    eligible=eligible_old+qualified

    def key(row):
        ids = row['proposed']['word']['input_ids']
        return row['category'],len(ids)-1,ids[-1]

    def verify(edges, n):
        if not edges:
            assert n==0
            return
        used = sorted({g for edge in edges for g in edge})
        A = np.array([[g in e for e in edges] for g in used],dtype=float)
        proof = milp(-np.ones(len(edges)),integrality=np.ones(len(edges)),bounds=Bounds(0,1),
                     constraints=LinearConstraint(A,0,1))
        assert proof.success and round(-proof.fun)==n

    pairs,edges,family_count = match_rows(eligible,key)
    verify(edges,len(pairs))
    old_family_mapping = {r['family'] for r in eligible_old}
    truly_new_families = {r['family'] for r in qualified} - old_family_mapping
    held_out = [r for r in eligible if not r['other_prompts']]
    more_strict,_,_ = match_rows(held_out,key)
    direct_new = {r['case_id'] for r in qualified}
    selected = {a:b for pair in pairs for a,b in (pair['names'],pair['names'][::-1])}
    for row in new:
        row['matched_to'] = selected.get(row['case_id'])
    con = dict(published_cases=len(new),publisher_normal_panel=21,source_qualified_upper=admitted_from_source,
          existing_survey_name_hits=sum(bool(r['survey_name_overlap']) for r in new),
          old_case_count_in_extended_graph=len(eligible_old),augmented_eligible_new=sorted(direct_new),
          new_families=sorted(truly_new_families),family_count=family_count,before=prior['maximum_pairs'],pairs=len(pairs),
          required=frozen['minimum'],upper_gain=len(pairs)-prior['maximum_pairs'],
          new_pairs=[p for p in pairs if set(p['names']) & direct_new],
          without_old_name_hits_pairs=len(more_strict),material_pass=len(pairs)>=frozen['minimum'],new_model_forwards=0)
    write_lines(D/'case_results.jsonl',new)
    save(D/'conclusion.json',con)
    save(D/'pairs.json',dict(pairs=pairs,family_edges=edges,new_family_mapping=family_new,old_family_mapping=family_old))
    save(D/'validation.json',dict(max_matching_recomputed=len(pairs),parent_verified=archived['parent']['receipt'],
          freeze_sha=file_sha(D/'freeze.json'),n_publish_rows=len(new),duplicate_keys=len({q['id'] for q in new})!=12,
          material_pass=con['material_pass'],new_native_values=0))
    with (D/'output.log').open('a',encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(),'CPU published reference',len(new),'/',len(new),
              'rows. Maximum pairs',con['pairs'],'prior',con['before'],'required',con['required'],file=log,flush=True)
    print(con,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='count':
        count()
