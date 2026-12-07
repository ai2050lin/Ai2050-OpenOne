"""Freeze a whole-family source comparison before opening the discovery attribution arrays."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import shutil
from urllib.parse import urlencode

import networkx as nx

from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    parent_receipt, read, readback, save, validate_plan,
)
from white_source_shape_field_preflight import OUT as PARENT, lines


OUT = PARENT.parent/'white_source_shape_community_preregister_v1'
SOURCE = Path(__file__)
RUN = 'qwen14-white-source-shape-community-preregister-v1'
METHOD = 'qwen14-white-source-shape-community-preregister.v1'
ARMS = ('recall','copy','shape','foil')
TRAIN_COUNTS = {'existing_referenced_open_atlas':27,'vg_visible_instances_supplement':3}
SALT = 'ai2050-white-source-community-v1:whole-family:'
SEED = 369801
RULES = {
    'input_identity': '384 frozen open examples; 46 behavior-qualified families are eligible for the paired source analysis, remaining 2 families remain adverse examples. Candidate fitting uses only 30 hash-assigned qualified families, frame 0; evaluation uses remaining 16, frame 1. These are analysis-separated families from an open dataset, not independent prospective confirmation.',
    'coordinates': 'Each node is (block, causal token site, original MLP unit), with all B0–B39 eligible and fixed sites noun end, actual attribute token, final input token. Do not translate graph adjacency into a computational causal connection.',
    'causal_context': 'For prompt pairs identical through a readout, native A and residual must agree there up to replay precision. Arm-dependent attribution there can come from a future-conditioned backward gradient. It is not evidence of earlier access to a later variation. Report native raw and signed attribution separately.',
    'primary_objective': 'Fixed white-minus-gray/grey group logit logsumexp difference. Score is A*gradient. Per row rank strictly positive scores globally and retain up to 64 (ties by block, token site, native unit). Preserve zeros, negative scores and unmatched rows. White-vs-other-colors conclusions require later data.',
    'secondary_objective': 'Reevaluate frozen community members under stable actual-first-token log probability. Record saturation and signed mass. Do not nominate a new primary graph based on this secondary ranking. Repeat the primary discovery excluding B38/B39 as secondary sensitivity, without promoting that result.',
    'tracks': {
        'shared': 'For each family intersect the two eligible sets from recall and copy; copy and recall must predict the same actual white token.',
        'recall': 'Recall set minus copy set, retaining shape and gray foil as separate negative arms.',
        'copy': 'Copy set minus recall set, retaining shape and gray foil as separate negative arms.',
    },
    'discovery_graph': 'Per track retain edges that co-occur in at least 4 training families and have observed minus product-marginal expectation >=1. Keep at most 512 edges, ordering by descending excess then observation count, then the natural node IDs. Weight is positive excess. These are discovery thresholds, not p-values.',
    'partition': {'optimizer':'NetworkX Louvain modularity, not Leiden','version':nx.__version__,
                  'resolutions':[.75,1.,1.5],'seed':SEED,'size_min':2,'size_max':12,
                  'retention':'Remove exact duplicate member sets across resolutions. Rank by sum of within-group edge excess divided by number of pairs, then member IDs. Keep up to three per track. No truncation of oversize groups.'},
    'replication': 'For the frozen groups use only frame 1 and analysis-held families. Test summed exact within-group pair co-selections against 4999 fixed-margin exchanges (seed 369801), preserving each family event row width and each node total within a track. For observed minus expected require >0 and multiplicity-adjusted p<=.05 across all carried group-level tests. Retain null-degenerate or no-candidate cases.',
    'activation_controls': 'Use only frame-0 training raw A to select 256 distinct equal-size matched groups. Each substituted node must have identical block and site. Match frequency of |A| in the prompt-level top 5% for that block/site within absolute 0.10 (per-arm family-weighted), and pooled RMS within 0.25 log2 units. Sample with a frozen seed, no duplicate within a group. Report unmatched candidate groups rather than claiming a comparison. Include historical fixed white B39 and same-budget B39 top attribution as descriptive comparison.',
    'specificity': 'In analysis-held families compare signed F1 attribution share (group signed sum divided by all-site all-layer absolute attribution with zero denominators marked missing) against frequency- and RMS-matched groups. Shared must exceed matched activity in each of recall and copy, and exceed shape and gray foil for each separately; source-specific must exceed matched groups and exceed the competing white arm. Use family paired bootstrap with 4999 resamples and corrected multiplicity, require a positive lower bound for all prespecified contrasts plus at least 12 usable families. Shape truth is missing, so this is only an other-task/no-literal-color control. Report primary and secondary objectives separately.',
    'interpretation': 'Passing selects candidates for prospective new-family native group removal, retain-only plus always-on baseline, layer/site/norm-matched ablation and exact recovery. No present causal or memory-store inference. Keep positive/negative branches, missing matches and counterexamples.',
}


def token_visibility(panel):
    packs = defaultdict(dict)
    for row in panel:
        key = row['family_id'],row['frame']
        packs[key][row['arm']] = row
    summary = Counter()
    cases = []
    for (family,frame),arms in packs.items():
        if set(arms)!=set(ARMS):
            raise ValueError('Unbalanced four-arm family')
        for a,b in combinations(ARMS,2):
            first,second = arms[a],arms[b]
            if first['token_sites']!=second['token_sites'] or len(first['input_ids'])!=len(second['input_ids']):
                raise ValueError('The two conditions do not share positional geometry')
            sites = first['token_sites']
            xa,xb = first['input_ids'],second['input_ids']
            visibility = [xa[:i+1]!=xb[:i+1] for i in sites]
            summary[frame,a,b,tuple(visibility)] += 1
            cases.append({'family_id':family,'frame':frame,'arms':[a,b],'token_sites':sites,'prefix_diff_visible':visibility})
    return cases,[{'frame':f,'arms':[a,b],'prefix_diff_visible':list(v),'families':n}
                  for (f,a,b,v),n in sorted(summary.items())]


def partition_families(panel):
    families = defaultdict(dict)
    for row in panel:
        if row['behavior_qualified_family']:
            families[row['source_scope']][row['family_id']] = row
    fit, eval_ = [], []
    for scope,n in TRAIN_COUNTS.items():
        ids = sorted(families[scope],key=lambda x:sha256((SALT+x).encode()).hexdigest())
        fit.extend(ids[:n]); eval_.extend(ids[n:])
    if len(fit)!=30 or len(eval_)!=16 or set(fit)&set(eval_):
        raise ValueError('Frozen analysis split differs from the audited 46 families')
    return {'fit_frame':0,'fit_families':fit,'eval_frame':1,'eval_families':eval_,'salt':SALT}


def prepare(archive):
    queries = {}
    for field,term in (('method',METHOD),('q','共归因'),('q','白色'),('q','神经元社区')):
        found = archive.request('/runs?'+urlencode({field:term,'limit':100}))
        if found['total']!=len(found['items']):
            raise ValueError('Truncated private archive search')
        queries[term] = [r['id'] for r in found['items']]
    if queries[METHOD]:
        raise ValueError('Exact preregistration already exists')
    proof = parent_receipt(archive,PARENT,('protocol.json','questions.jsonl','frozen-contract.json','candidate-panel.jsonl'))
    if proof['status']!='current_center_verified':
        raise ValueError('Currently verified material parent required')
    panel = lines(PARENT/'candidate-panel.jsonl')
    if digest(panel)!=read(PARENT/'frozen-contract.json')['panel_sha256']:
        raise ValueError('Material panel changed')
    cases,summary = token_visibility(panel)
    split = partition_families(panel)
    first_ids = sorted({row['original_first'] for row in panel if row['arm'] in ('recall','copy') and row['behavior_qualified_family']})
    if len(first_ids)!=1:
        raise ValueError('Primary output matching expectation differs')
    selection = {'rules':RULES,'split':split,'parent':proof,'same_white_first_token_ids':first_ids}
    plan = read(PARENT/'protocol.json')
    plan.update(title='白色同 token 来源的共归因分组规则冻结',
                objective='在打开新归因矩阵之前冻结家族划分、上下文可见性与原生单元社区对照。',
                principle='按家族切开已打开面板，分开回忆、抄色、另属性和灰色对照。',
                hypothesis='共有与来源偏好社区可以在配对控制和同层活跃度对照后区分。',
                alternatives='常高幅值单元的共现、题面泄漏、上游早位置的梯度来自后续选源。',
                criteria='归因数据仍未查看。登记 30/16 家族、三个位置的可见性和可执行的共归因图门。')
    plan['analysis'] = {'method_version':METHOD,'code_sha256':file_sha(SOURCE),'scoring_sha256':digest(selection),
        'selection':selection,'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(plan)
    check = archive.preflight(plan)
    if not any(r['run_id']==proof['run_id'] and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing material acquisition match')
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    save(OUT/'centre-search.json',{'queries':queries,'material_parent':proof})
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SOURCE,OUT/SOURCE.name)
    reg = archive.start(check,RUN,'analysis_only','只读取冻题和行为分组，预注册共归因分析，未打开新的归因值。',proof['run_id'])
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registered plan mismatch')
    save(OUT/'registration.json',reg)
    save(OUT/'case_results.json',cases)
    save(OUT/'frozen-graph-rules.json',selection)
    save(OUT/'conclusion.json',{'visibility':summary,'fit_n':len(split['fit_families']),'eval_n':len(split['eval_families']),
        'frozen_rules_sha256':digest(selection),'attribution_opened':False,'gpu_seconds':0})
    (OUT/'runtime.log').write_text('Frozen before any new attribution access. Only tokenized open metadata was used.\n',encoding='utf-8')


def main():
    checked_dir(OUT,128*2**20,operation='白色共归因发现与复核规则冻结')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive)
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol',SOURCE.name:'script','runtime.log':'log'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json','frozen-graph-rules.json'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in files.items()]})
    path = OUT/'server-receipt.json'
    receipt = read(path) if path.is_file() else archive.submit(RUN,manifest,'completed','在原生场归因统计前冻结配对、分组和复核规则。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
