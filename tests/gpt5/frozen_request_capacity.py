"""Freeze and count independent named-object pairs for the fixed request predictor."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import re
import shutil
import sys
from urllib.parse import urlencode

from frozen_request_replication_history import D, CALIBRATED, TRANSFER, TRAIN, METHOD, Client, checked_dir, file_sha, read, save
from full_request_shift import CUES, MODEL, STEM, digest, lines, write_lines
from unaided_colour_memory import WORDNET, WN_SHA, validate_plan

ENTRY = Path(__file__).resolve()
REF = D.parent/'typical_photo_conflict_v1'
ORIG = D.parent/'unaided_name_colour_memory_v1'
TITLE = '冻结问色预测器在既有典型色调查中的独立新物对容量'
WHY = '新增对固定全词表预测器的前瞻复现容量核对。只复用开放人类典型色与原题元数据，沿用原请求、家族和错名对照约束。与旧颜色实物真值面板的容量不同。'
METHOD += '-capacity'
INPUTS = {REF: ('materials.jsonl','questions.jsonl','protocol.json'),
          ORIG: ('questions.jsonl',), TRAIN: ('questions.jsonl',),
          TRANSFER: ('questions.jsonl','fit.npz','protocol.json'),
          CALIBRATED: ('paired-results.jsonl','weight.json')}
COMPARISONS = ('constant','shift','wrong_mixture')
BASIC = 'black blue brown gray green orange pink purple red white yellow'.split()
RULE = dict(
    sample='Use 623 survey names with their published archived typical-colour metadata only. Require a single strong generic human consensus (reuse original survey strength rules, no photograph-based labels), standard English names and exact WordNet lexical support for category, reject the original substring colour cues. No reading target transcripts or sealed samples before or during this audit.',
    novelty='Join held candidates with all open original family registry members using canonical name, original family ID, CoDa identity, exact first WordNet noun sense or alias, last word with WordNet singularisation and shared first-sense immediate hypernym. Exclude components containing any of the 53 calibration or 42 reused forecast families. Count other-frame prior appearance and exact token overlap in checked open parents separately. Unknown outside verified parents. If supplies permit, separately count distinct families for names absent from all checked model question registries.',
    matching='Use exact same first-sense WordNet noun lexfile, absolute last padded token position and final token ID. Both source arms independently tokenized in original Qwen template, max input length 64, differing only by original 3409/1894. Build an edge when at least one pair of eligible nouns from different family components meets that key. Maximum cardinality matching, one appearance per family. Prefer choices deterministically by source keys, with no model outcome filtering.',
    power='Minimum 21 disjoint pairs. Plug-in planning as sensitivity: estimate joint pass probability using 40000 Gaussian draws per candidate size 21 to 64, starting from the three frozen historical paired gains and sample covariance (seed 3270). Require sample mean >=0.10 nat and positive simultaneous lower t bounds, with old standard deviations plugged in. Smallest n with >=80% joint probability, at least 21. If none hit by 64, record insufficient planning support. Dependence on historical means/variance, cross-panel shift and t/bootstrap differences must be stated.',
    scope='No forward or intervention. The 24 independent near-class external fact pairs and the 18 disagreement families are separate gates. If sufficient, open a distinct acquisition using only the fixed predictor and orthogonal held-out evaluation. If insufficient, archive the precise blocking comparisons before selecting an independent primary source.',
)


def power_plan():
    import numpy as np
    from scipy.stats import t
    historical = np.array([[row['gain'][key] for key in COMPARISONS]
                           for row in lines(CALIBRATED/'paired-results.jsonl')])
    assert historical.shape == (21, 3)
    means = historical.mean(0)
    covariance = np.cov(historical, rowvar=False)
    null = np.random.default_rng(3270).multivariate_normal([0., 0., 0.], covariance, size=40000)
    estimates = {}
    for n in range(21, 65):
        standard_error = np.sqrt(covariance.diagonal() / n)
        required = np.maximum(.10, t.ppf(1 - .025/3, n - 1) * standard_error)
        estimates[n] = float(((means + null / n**.5) > required).all(1).mean())
    return dict(required=next((n for n,power in estimates.items() if power >= .80), None),
                joint=estimates, historical_means=means.tolist(), covariance=covariance.tolist(),
                scope='Plug-in planning on historical pairs only, not a power guarantee for new families')


def freeze(token):
    if (D/'registration.json').exists():
        return print(read(D/'registration.json')['id'], flush=True)
    checked_dir(D, 2**30, operation=TITLE)
    client = Client(token_file=token)
    exact = client.request('/runs?' + urlencode(dict(method=METHOD,limit=100)))
    existing = read(D/'history.json')
    parents = {}
    for folder,names in INPUTS.items():
        parent = existing['parents'][folder.name]
        r = client.request('/runs/'+parent['run']+'/receipt?verify=true')
        assert r['receipt_sha256'] == parent['receipt'] and r['readback_verified'] and not r['missing_core_roles']
        hashes = {a['name']:a['sha256'] for a in r['artifacts']}
        assert all(file_sha(folder/n) == hashes[n] for n in names)
        parents[folder.name] = dict(run=parent['run'],receipt=parent['receipt'],files={n:hashes[n] for n in names})
    assert file_sha(WORDNET/'wordnet.zip') == WN_SHA
    tk = {n:file_sha(MODEL/n) for n in ('tokenizer.json','tokenizer_config.json','config.json')}
    old = read(TRANSFER/'protocol.json')['acquisition']
    save(D/'source.json',dict(parents=parents,search=exact,tokenizer=tk,wordnet=WN_SHA,forward_model=old['model_snapshot']))
    seal = dict(rules=RULE,power=power_plan(),source=file_sha(D/'source.json'),history=file_sha(D/'history.json'),
                predictor=file_sha(D/'upstream-seal.json'))
    save(D/'freeze.json',seal)
    shutil.copyfile(REF/'questions.jsonl',D/'questions.jsonl')
    orig = read(REF/'protocol.json')
    code = file_sha(ENTRY)
    plan = orig | dict(title=TITLE,objective=WHY,principle=RULE['matching'],hypothesis='现有公开典型色调查能支持固定预测器所需的新家族匹配物对。',
        alternatives='旧家族或精确题面重合，典型色参照不足，题长和末词不匹配。',
        criteria=RULE['power'],entrypoint_sha256=code,execution_args=['count'],
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=code,
                      selection=dict(freeze=file_sha(D/'freeze.json'),rules=RULE),
                      required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    save(D/'protocol.json',plan)
    pf = client.preflight(plan)
    save(D/'preflight.json',pf)
    parent = parents[REF.name]['run']
    assert any(m['run_id']==parent and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    record = client.start(pf,'new-family-cap-'+digest(plan)[:18],'analysis_only',WHY,parent)
    save(D/'registration.json',record)
    shutil.copyfile(ENTRY,D/'test.py')
    print(record['id'], 'minimum pairs:', seal['power']['required'], flush=True)


def name_key(text):
    return ' '.join(re.findall('[a-z]+', text.lower()))


def taxonomy():
    nouns, singular, attributes = {}, {}, {}
    with ZipFile(WORDNET/'wordnet.zip') as z:
        for row in z.read('wordnet/index.noun').decode('ascii').splitlines():
            if row and not row.startswith(' '):
                fields = row.split()
                nouns[fields[0]] = fields[-int(fields[2])]
        for row in z.read('wordnet/noun.exc').decode('ascii').splitlines():
            plural, *roots = row.split()
            singular[plural] = roots
        for row in z.read('wordnet/data.noun').decode('ascii').splitlines():
            if row and not row.startswith(' '):
                fields = row.split('|',1)[0].split()
                pointer = 4 + 2*int(fields[3],16)
                parents = [fields[i+1] for i in range(pointer+1,pointer+1+4*int(fields[pointer]),4)
                           if fields[i] in ('@','@i') and fields[i+2]=='n']
                attributes[fields[0]] = (fields[1], parents)
    return nouns, singular, attributes


def model_records():
    known = {f.name:lines(f/'questions.jsonl') for f in (ORIG,TRAIN,TRANSFER)}
    original = {q['id']:q for q in known[ORIG.name]}
    discovered = {q['id']:q['family_id'] for q in known[TRAIN.name] if q['condition']=='word'}
    exposed = {q['id']:q['family_id'] for q in known[TRANSFER.name] if not q['anchor'] and q['arm']=='word'}
    assert len(discovered)==53 and len(exposed)==42
    assert not discovered.keys() & exposed.keys() and not set(discovered.values()) & set(exposed.values())
    assert all(original[k]['family_id']==f for k,f in (discovered|exposed).items())
    return known, original, set(discovered.values()) | set(exposed.values())


def candidate_tokens(tokenizer, name):
    records = {}
    for arm in ('word','color'):
        prompt = STEM.format(noun=name,request=arm)
        actual = tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,
                                              add_generation_prompt=True,enable_thinking=False)
        encoded = tokenizer(actual,add_special_tokens=False,return_offsets_mapping=True)
        i = actual.index('object called ')+len('object called ')
        assert actual[i:i+len(name)] == name
        span = [k for k,(lo,hi) in enumerate(encoded.offset_mapping) if lo<i+len(name) and hi>i]
        records[arm] = dict(prompt=prompt,input_ids=encoded.input_ids, span=span)
    word, color = [records[a]['input_ids'] for a in ('word','color')]
    diffs = [(i,a,b) for i,(a,b) in enumerate(zip(word,color)) if a!=b]
    valid = bool(len(word)==len(color) and len(word)<=64 and len(diffs)==1 and diffs[0][1:]==(3409,1894)
                 and records['word']['span'] and records['word']['span']==records['color']['span'])
    return records, diffs, valid


def graph_families(rows, original, old_families, taxonomy_data):
    import networkx as nx
    nouns, singular, attributes = taxonomy_data
    graph = nx.Graph()
    owners = {}

    def connect(node, name, coda, family):
        norm = name_key(name)
        head = norm.split()[-1]
        lemma = name.replace(' ','_')
        sense = nouns.get(lemma)
        if not sense:
            sense = next((nouns[variant] for variant in singular.get(lemma,[]) if variant in nouns), None)
        cat, parents = attributes.get(sense, (None, []))
        graph.add_node(node)
        keys = [('identity',norm), *[('tail',w) for w in [head,*singular.get(head,[])]]]
        keys += [('coda',key) for key in coda]
        keys += [('parent',p) for p in parents]
        if sense: keys.append(('sense',sense))
        if family: keys.append(('family',family))
        for key in keys:
            graph.add_edge(node,owners.setdefault(key,node))
        return dict(category=cat,first_sense=sense,parents=parents,keys=keys)

    for q in original.values():
        if q['family_id'] in old_families:
            connect(('historic',q['id']),q['noun'],[q['id']],q['family_id'])
    for row in rows:
        node = ('candidate',row['case_id'])
        row.update(connect(node,row['name'],[h['id'] for h in row['human'] if h['source']=='CoDa'],None))
    nodes = {}
    components = []
    for items in nx.connected_components(graph):
        family = digest(sorted(items))[:16]
        old = sorted(original[key]['noun'] for kind,key in items if kind=='historic')
        new = sorted(key for kind,key in items if kind=='candidate')
        components.append(dict(id=family,members=new,historical_names=old))
        nodes.update({key:(family,old) for key in new})
    return nodes, sorted(components,key=lambda r:r['id'])


def match_rows(rows, key):
    import networkx as nx
    from itertools import combinations
    bins = defaultdict(dict)
    graph = nx.Graph()
    for r in rows:
        datum = key(r)
        group = r['family']
        bins[datum].setdefault(group,r['case_id'])
        graph.add_node(group)
    for datum, group in sorted(bins.items()):
        for a,b in combinations(sorted(group),2):
            if not graph.has_edge(a,b):
                graph.add_edge(a,b,names=[group[a],group[b]])
    matched = sorted(sorted(pair) for pair in nx.max_weight_matching(graph,maxcardinality=True))
    pairs = [dict(families=pair,names=graph.edges[tuple(pair)]['names']) for pair in matched]
    return pairs, sorted(tuple(sorted(edge)) for edge in graph.edges), graph.number_of_nodes()


def count():
    from transformers import AutoTokenizer
    plan = read(D/'protocol.json')
    assert file_sha(ENTRY)==plan['entrypoint_sha256'] and digest(plan)==read(D/'preflight.json')['plan_sha256']
    assert file_sha(D/'freeze.json')==plan['analysis']['selection']['freeze']
    assert read(D/'registration.json')['state']=='running'
    frozen = read(D/'freeze.json')
    assert file_sha(D/'source.json')==frozen['source'] and file_sha(D/'upstream-seal.json')==frozen['predictor']
    source = read(D/'source.json')
    assert all(file_sha(D.parent/f/n)==h for f,v in source['parents'].items() for n,h in v['files'].items())
    assert all(file_sha(MODEL/n)==h for n,h in source['tokenizer'].items())
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model, original, old_families = model_records()
    exact,name_hits = defaultdict(list),defaultdict(list)
    for folder, questions in model.items():
        for q in questions:
            source_key = [folder,q['case_id']]
            if q.get('input_ids'):
                exact[tuple(q['input_ids'])].append(source_key)
            name_hits[name_key(q['noun'])].append(source_key)
    rows = []
    for data in lines(REF/'materials.jsonl'):
        row = {k:data[k] for k in ('case_id','name','human','human_mode','cue','sources')}
        name = row['name']
        human = {h['colour'] for h in row['human'] if h['strong'] and h['scope']=='generic'}
        valid = re.fullmatch('[a-z]+(?:[ -][a-z]+)*',name) is not None and not any(c in name for c in CUES)
        row.update(strong=(len(human)==1 and row['human_mode'] in BASIC and human=={row['human_mode']}),
                   safe_name=valid, other_prompts=name_hits[name_key(name)], output=None,eos=None,model_measured=False)
        rows.append(row)
    assert sorted(r['case_id'] for r in rows)==sorted(q['case_id'] for q in lines(D/'questions.jsonl')) and len(rows)==623
    nodes,components = graph_families(rows,original,old_families,taxonomy())
    for row in rows:
        row['family'],row['historical_family_members'] = nodes[row['case_id']]
        reasons = []
        if not row['strong']: reasons.append('缺一致且强的通指物体人类典型色')
        if not row['safe_name']: reasons.append('物名拼写不合格或含颜色线索')
        if row['category'] is None: reasons.append('缺可复核的 WordNet 名词类别')
        if row['historical_family_members']: reasons.append('与原预测器家族相连')
        if row['safe_name']:
            proposed, diffs, valid = candidate_tokens(tokenizer,row['name'])
            row.update(proposed=proposed, request_token_changes=diffs, valid_input=valid,
                       exact={a:exact[tuple(q['input_ids'])] for a,q in proposed.items()})
            if not valid: reasons.append('两臂分词差异或输入长度未过门')
            if any(row['exact'].values()): reasons.append('查到相同完整输入')
        row.update(noun=row['name'],expected=row['human_mode'], exclusions=reasons,
                   missing='无，本轮只核对材料和分词，未运行模型。')
    rows.sort(key=lambda r:r['case_id'])
    eligible = [r for r in rows if not r['exclusions']]

    def key(r):
        ids = r['proposed']['word']['input_ids']
        return (r['category'],len(ids)-1,ids[-1])

    pairs,edges,n = match_rows(eligible,key)
    by_category,category_edges,_ = match_rows(eligible,lambda r:r['category'])
    fresh_pairs,_,fresh_families = match_rows([r for r in eligible if not r['other_prompts']],key)
    from scipy.optimize import Bounds, LinearConstraint, milp
    import numpy as np
    if edges:
        groups = sorted(set(sum((list(pair) for pair in edges),[])))
        matrix = np.array([[g in e for e in edges] for g in groups],dtype=float)
        solve = milp(-np.ones(len(edges)),integrality=np.ones(len(edges)),bounds=Bounds(0,1),
                     constraints=LinearConstraint(matrix,0,1))
        assert solve.success and round(-solve.fun)==len(pairs)
    selected = {a:b for pair in pairs for a,b in [pair['names'],pair['names'][::-1]]}
    for r in rows:
        r['matched_to'] = selected.get(r['case_id'])
    by_id = {r['case_id']:r for r in rows}
    for a,b in selected.items():
        assert by_id[a]['family']!=by_id[b]['family'] and key(by_id[a])==key(by_id[b])
    minimum = frozen['power']['required']
    con = dict(total=len(rows),strong=sum(r['strong'] for r in rows),
        clear_names=sum(r['strong'] and r['safe_name'] for r in rows),eligible=len(eligible),families=n,
        maximum_pairs=len(pairs),category_only_pairs=len(by_category),unmatched_upper=n//2,
        eligible_known_old_other_prompt=sum(bool(r['other_prompts']) for r in eligible),
        eligible_candidates_without_name_hit=sum(not r['other_prompts'] for r in eligible),
        no_name_hit_families=fresh_families,no_name_hit_pairs=len(fresh_pairs),
        exact_hit_names=sum(any(r.get('exact',{}).values()) for r in rows),
        exclusion_reasons=dict(Counter(reason for r in rows for reason in r['exclusions'])),
        min_pairs=minimum,material_pass=minimum is not None and len(pairs)>=minimum,
        power=frozen['power'],forward_count=0,exposure='Exact and name checks limited to three open parent registries. Global exposure unknown.')
    write_lines(D/'case_results.jsonl',rows)
    save(D/'families.json',components)
    save(D/'pairs.json',dict(pairs=pairs,family_edges=edges,category_edges=category_edges,unseen_name_pairs=fresh_pairs))
    save(D/'conclusion.json',con)
    save(D/'validation.json',dict(all_cases=len(rows),max_pairs_graph_and_integer_program=len(pairs),
         matching_edges=len(edges),paired_distinct_families=2*len(pairs),verified_sources=file_sha(D/'source.json'),
         frozen=file_sha(D/'freeze.json'),new_native_values=0,passed=con['material_pass']))
    with (D/'output.log').open('a',encoding='utf8') as logfile:
        print(datetime.now(timezone.utc).isoformat(), 'CPU material capacity',len(rows),'/',len(rows),
              'candidates; frozen required pairs:',minimum,'actual maximum:',len(pairs),file=logfile,flush=True)
    print(con | {'power':None},flush=True)


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    elif sys.argv[1]=='count':
        count()
