"""Diagnose the frozen white group failures on the already opened two-frame panel."""

from collections import Counter, defaultdict
from math import prod
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np

import white_source_shape_community_discovery as groups
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, parent_receipt, read, readback, save, validate_plan,
)
from white_source_shape_field_preflight import lines


OUT = groups.OUT.parent/'white_source_community_failure_diagnostic_v1'
SCRIPT = Path(__file__)
RUN = 'qwen14-white-source-community-open-failure-diagnostic-v1'
METHOD = 'qwen14-white-source-community-open-failure-diagnostic.v1'
RULES = {
    'scope':'Descriptive analysis of the opened 46 families. Keep all nine groups, group tracks, 64-positive selection, original controls and original no-pass status fixed. No new GPU, candidates or inferential replication claims.',
    'cells':'Read both frames for both original family splits. Report family-normalized observed within-group pair count, fixed-margin null mean and excess separately. Compare frame 1 minus frame 0 within fit families, other families minus fit families at frame 0, and the residual interaction. No multiplicity claims on already known data.',
    'activation':'Frame 0 fit families only. Use immutable frequency and RMS definitions from the candidate study. Count alternatives at identical block and site passing frequency alone, RMS alone, and both, excluding any original group member. Report if even the product of pool sizes is below 256. This upper bound ignores across-node conflicts and canonical group deduplication. Preserve original matched sets unchanged.',
    'output':'For each open cell report primary signed share, recall-minus-copy, source-minus-shape and source-minus-foil. Shape labels lack external truth. Record separately the prior two cells and the newly cross-tabulated cells.',
}


def log(message):
    print(message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(message,file=stream,flush=True)


def prepare(archive):
    exact = archive.request('/runs?'+urlencode({'method':METHOD,'limit':1}))
    if exact['total']:
        raise ValueError('Exact diagnostic already registered')
    related = {q:archive.request('/runs?'+urlencode({'q':q,'limit':30})) for q in ('白色同 token','共归因','家族与句式')}
    paths = ('protocol.json','questions.jsonl','frozen-communities.json','conclusion.json','registered-preflight.json')
    proof = parent_receipt(archive,groups.OUT,paths)
    if proof['status']!='current_center_verified' or not read(groups.OUT/'readback.json')['all_objects_read_back']:
        raise ValueError('Verified previous analysis required')
    field_proof = read(groups.OUT/'centre-search.json')['sources']['full_fields']
    live = archive.request('/runs/'+field_proof['run_id']+'/receipt?verify=false')
    if not read(groups.FIELD_OUT/'readback.json')['all_objects_read_back'] or live['receipt_sha256']!=field_proof['current_receipt_sha256']:
        raise ValueError('Frozen field receipt has changed')
    for name,value in field_proof['files'].items():
        if file_sha(groups.FIELD_OUT/name)!=value:
            raise ValueError('Frozen native source hash differs: '+name)
    plan = read(groups.OUT/'protocol.json')
    selection = {'rules':RULES,'parent':proof,'fields':field_proof}
    plan.update(title='白色九组共归因失败的家族与句式交叉诊断',
        objective='区分原门失败与对照容量不足的环节，不重选候选。',
        principle='固定原名单，在已开数据交叉复算家族与句式，以及训练期活跃度对照池。',
        hypothesis='换问法和换家族可能各有可定位的影响；部分组缺匹配单元。',
        alternatives='两维交互、经常入选引起的表观成组、边际分布退化。',
        criteria='交叉四格完整、指标可复算、失败和缺分析对照单列，原结论保留。')
    plan['analysis'] = {'method_version':METHOD,'code_sha256':file_sha(SCRIPT),'scoring_sha256':digest(selection),
        'selection':selection,'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(plan)
    check = archive.preflight(plan)
    source = field_proof['run_id']
    if not any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('No exact native acquisition match')
    reg = archive.start(check,RUN,'analysis_only','固定九组后拆分家族、句式和基线覆盖的失败条件，使用已开原场。',source)
    if reg['preflight_id']!=check['preflight_id'] or reg['plan_sha']!=digest(plan):
        raise ValueError('Registration digest or receipt differs')
    save(OUT/'centre-search.json',{'exact_method_matches':0,'related':{q:[r['id'] for r in v['items']] for q,v in related.items()},'parents':selection})
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    shutil.copyfile(groups.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    save(OUT/'registration.json',reg)


def match_diagnostics(frozen,popular,squares,n):
    pools = {}
    rms = np.sqrt(squares/n)
    local = np.arange(groups.UNITS)
    for group in frozen:
        attempts = []
        for node in group['members']:
            indices = node//groups.UNITS*groups.UNITS+local
            indices = indices[~np.isin(indices,group['members'])]
            a = (rms[indices]>=rms[node]/2**.25)&(rms[indices]<=rms[node]*2**.25)
            f = np.max(np.abs(popular[:,indices]-popular[:,node,None]),axis=0)<=.10+np.finfo(np.float64).eps
            attempts.append({'node':groups.coordinate(node),'rms':float(rms[node]),'freq_by_arm':popular[:,node].tolist(),
                'frequency_only_eligible':int(f.sum()),'rms_only_eligible':int(a.sum()),'both_eligible':int((a&f).sum())})
        cap = prod(r['both_eligible'] for r in attempts)
        pools[group['id']] = {'fixed_matches':len(group['matched']),'members':attempts,
            'product_upper_bound_of_matched_sets':cap,'provably_below_256':cap<256}
    return pools


def analyse():
    frozen = read(groups.OUT/'frozen-communities.json')['groups']
    split = read(groups.RULES_OUT/'frozen-graph-rules.json')['split']
    cohorts = {'fit':split['fit_families'],'other':split['eval_families']}
    roster = {name:k for k,ids in cohorts.items() for name in ids}
    panel = [row for row in lines(OUT/'questions.jsonl') if row['family_id'] in roster]
    if len(panel)!=368 or len(frozen)!=9:
        raise ValueError('Frozen family panel or candidate list drifted')
    events = defaultdict(lambda:defaultdict(dict))
    share = defaultdict(lambda:defaultdict(dict))
    popular = np.zeros((len(groups.ARMS),groups.FEATURES),dtype=np.float64)
    squares = np.zeros(groups.FEATURES,dtype=np.float64)
    counts = Counter()
    groups.progress = log
    for row,field,a in groups.case_fields(panel,want_a=True):
        f,arm = row['family_id'],row['arm']
        key = roster[f],row['frame']
        first_margin = field[1]
        events[key][f][arm] = groups.top_positive(first_margin,64)
        l1 = np.abs(first_margin).sum(dtype=np.float64)
        share[key][f][arm] = [float(first_margin[g['members']].sum(dtype=np.float64)/l1) if l1 else None for g in frozen]
        if key==('fit',0):
            counts[arm] += 1
            squares += np.square(a.reshape(-1),dtype=np.float64)
            k = int(np.ceil(.05*groups.UNITS))
            for loc,units in enumerate(np.abs(a.reshape(-1,groups.UNITS))):
                cut = np.partition(units,groups.UNITS-k)[groups.UNITS-k]
                main = np.flatnonzero(units>cut)
                tie = np.flatnonzero(units==cut)[:k-len(main)]
                popular[groups.ARM_INDEX[arm],loc*groups.UNITS+np.concatenate((main,tie))] += 1
    if any(counts[arm]!=30 for arm in groups.ARMS):
        raise ValueError('Frame 0 activity controls use an unexpected panel')
    popular /= np.array([counts[arm] for arm in groups.ARMS])[:,None]
    matching = match_diagnostics(frozen,popular,squares,sum(counts.values()))
    cells = {}
    for cohort,families in cohorts.items():
        for frame in (0,1):
            rows = events[cohort,frame]
            if set(rows)!=set(families) or any(set(x)!=set(groups.ARMS) for x in rows.values()):
                raise ValueError('Cohort is missing frozen arms')
            cell = cells[cohort+str(frame)] = {}
            for i,(track,data) in enumerate(groups.track_rows(rows,families).items()):
                selected = [g for g in frozen if g['track']==track]
                null = groups.cooccurrence(data,selected,groups.SEED+i)
                for j,g in enumerate(frozen):
                    if g['id'] not in null:
                        continue
                    values = share[cohort,frame]
                    pairs = null[g['id']]
                    source = ('recall','copy') if track=='shared' else (track,)
                    contrast = {}
                    for a,b in [('recall','copy'),*((a,b) for a in source for b in ('shape','foil'))]:
                        diffs = [r[a][j]-r[b][j] for r in values.values() if r[a][j] is not None and r[b][j] is not None]
                        contrast[a+'-'+b] = {'n':len(diffs),'mean':float(np.mean(diffs)) if diffs else None}
                    cell[g['id']] = pairs | {'families':len(families),
                         'excess_per_family':(pairs['observed']-pairs['null_mean'])/len(families),'signed_share_differences':contrast}
            log(f'Open diagnostic cell {cohort}{frame} complete, {len(families)} families.')
    differences = {}
    for g in frozen:
        name = g['id']
        a,b,c,d = (cells[k][name]['excess_per_family'] for k in ('fit0','fit1','other0','other1'))
        differences[name] = {'frame_shift_on_fit':b-a,'family_shift_on_frame0':c-a,'interaction':d-c-b+a}
    save(OUT/'case_results.json',{'cells':cells,'matching':matching,'opened_family_signed_share':{f'{c}{s}':v for (c,s),v in share.items()}})
    save(OUT/'conclusion.json',{'original_replicated':0,'fixed_groups':len(frozen),'open_diagnostic_only':True,
      'family_normalized_excess_contrasts':differences,'matching_below_capacity':sum(p['provably_below_256'] for p in matching.values()),
      'matching_with_zero_member_pool':sum(p['product_upper_bound_of_matched_sets']==0 for p in matching.values()),'new_gpu_seconds':0})


def main():
    checked_dir(OUT,512*2**20,operation='白色九组开放失败诊断')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive)
    if not (OUT/'conclusion.json').is_file():
        analyse()
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
             SCRIPT.name:'script','runtime.log':'log','registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility'}
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in files.items()]})
    rp = OUT/'server-receipt.json'
    receipt = read(rp) if rp.is_file() else archive.submit(RUN,manifest,'completed','开放失败诊断，冻结候选、原门和证据范围不变。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__ == '__main__':
    main()
