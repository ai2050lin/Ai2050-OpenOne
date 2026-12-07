"""Check competition and factual-control coverage using already opened archives."""

from collections import Counter, defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.special import logsumexp

from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, parent_receipt, read, readback, save, validate_plan,
)
from white_source_shape_field_preflight import OUT as CONTROL, lines
from white_source_shape_field_discovery import OUT as FIELD
from white_source_shape_field_calibration_v2 import OUT as V2
from white_source_community_failure_diagnostic import OUT as DIAGNOSTIC


ROOT = FIELD.parent
OUT = ROOT/'white_source_competition_capacity_v1'
SCRIPT = Path(__file__)
METHOD = 'qwen14-white-source-competition-open-capacity.v1'
RUN = 'qwen14-white-source-competition-open-capacity-v1'
CARDS = ROOT/'routine-work/run-7mjvxz9f'
LEXICAL = ROOT/'memory_colours_fresh_capacity_v1'
RULES = {
    'boundary':'Opened archive only; compute how many cases would have enough competitive margin for a future calibration. Do not evaluate any sealed panel or admit an existing case into prospective confirmation.',
    'pair_gap_bins':[.5,2.0], 'max_actual_first_probability':.95, 'saturated_at':.99,
    'open_white_pair':'Both recall and copy give the same actual token from the archived white-answer list, abs(white-gray grouped logit margin)<=2.0 and P(actual first)<=.95 for both arms, and both templates per family are required. Keep failures. These thresholds describe near-competition; an unmeasured surface variant or alternative color might still dominate.',
    'factual_controls':'Keep authored shape evidence in the archived cards separate from external object shape labels. Missing independent shape truth cannot be filled from the model output.',
    'capacity':'Compare readily auditable sources only. Previously seen phase-3700 card families and white-discovery families are out of eligible new sets. A historical lexical eligibility count that lacks factual shape/corresponding scores stays an upper bound, not a certified count.',
}


def prepare(archive):
    query = {}
    for field,term in (('method',METHOD),('q','白色'),('q','竞争答案'),('q','形状对照')):
        page = archive.request('/runs?'+urlencode({field:term,'limit':100}))
        if page['total']!=len(page['items']):
            raise ValueError('Truncated archive search')
        query[term] = [row['id'] for row in page['items']]
    if query[METHOD]:
        raise ValueError('Exact audit already registered')
    prior = read(DIAGNOSTIC/'centre-search.json')['parents']['fields']
    live = archive.request('/runs/'+prior['run_id']+'/receipt?verify=false')
    if not read(FIELD/'readback.json')['all_objects_read_back'] or prior['current_receipt_sha256']!=live['receipt_sha256']:
        raise ValueError('White fields no longer match the completed readback')
    for name,sha in prior['files'].items():
        if file_sha(FIELD/name)!=sha:
            raise ValueError('White artifact changed: '+name)
    v2 = parent_receipt(archive,V2,('native-attribution-v2.npz','protocol.json'))
    cards_receipt = read(CARDS/'server-receipt.json')
    native_names = tuple(a['name'] for a in cards_receipt['artifacts'] if a['role']=='native_field')
    cards = parent_receipt(archive,CARDS,('questions.jsonl','protocol.json',*native_names))
    if cards['status']!='current_center_verified' or v2['status']!='current_center_verified':
        raise ValueError('Archived card or reused calibration provenance did not verify')
    lex = parent_receipt(archive,LEXICAL,('case_results.jsonl','conclusion.json'))
    contract = parent_receipt(archive,CONTROL,('frozen-contract.json',))
    plan = read(FIELD/'protocol.json')
    model_keys = ('model_snapshot','tokenizer_sha256')
    for origin in (V2,CARDS):
        source_plan = read(origin/'protocol.json')
        if any(source_plan['acquisition'][key]!=plan['acquisition'][key] for key in model_keys):
            raise ValueError('Model scores require the same snapshot and tokenizer')
    scoring = {'rules':RULES,'white_fields':prior,'v2':v2,'open_cards':cards,'open_capacity':lex,'white_palette':contract}
    plan.update(title='白色与档案页开放材料的真实竞争窗口及形状真值容量',
                objective='区分目标白灰接近、首词不饱和及独立可复测试题。',
                principle='按归档双目标与原生 BF16 词表重算，使用事前诊断区间。',
                hypothesis='现有低竞争材料不足以做首词切换与保持其他属性的独立确认。',
                alternatives='白灰分差变小但另一颜色已经占优，或形状只是答案格式对照。',
                criteria='384 道开放白题和 144 道旧档案干预题逐条核验，并逐项标记新材料缺口。')
    plan['analysis'] = {'method_version':METHOD,'code_sha256':file_sha(SCRIPT),'scoring_sha256':digest(scoring),
                        'selection':scoring,'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(plan)
    check = archive.preflight(plan)
    origin = prior['run_id']
    if not any(r['run_id']==origin and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('No exact open field match')
    reg = archive.start(check,RUN,'analysis_only','复用开放双目标和已有档案清洁基线，锁定新材料的竞争与形状缺口。',origin)
    if reg['preflight_id']!=check['preflight_id'] or reg['plan_sha']!=digest(plan):
        raise ValueError('Registration does not match')
    save(OUT/'centre-search.json',{'queries':query,'parents':scoring})
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',check)
    shutil.copyfile(FIELD/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    save(OUT/'registration.json',reg)


def measurement(logp,margin):
    if not np.isfinite(logp) or not np.isfinite(margin) or logp>0:
        raise ValueError('Invalid probability or margin')
    gap = abs(margin)
    competitive = gap<=RULES['pair_gap_bins'][1]
    unsaturated = logp<=np.log(RULES['max_actual_first_probability'])
    return {'winner_logp':float(logp),'winner_probability':float(np.exp(logp)),
        'white_minus_gray':float(margin),'gap_bin':'up_to_0.5' if gap<=RULES['pair_gap_bins'][0] else ('0.5_to_2' if competitive else 'over_2'),
        'saturated':bool(logp>=np.log(RULES['saturated_at'])),'unsaturated':bool(unsaturated),
        'pair_gap_at_most_2':bool(competitive),'screen':bool(competitive and unsaturated)}


def analyse():
    frozen = read(CONTROL/'frozen-contract.json')
    palette = frozen['palette']
    white_forms = set(palette['white'])
    questions = {r['case_id']:r for r in lines(FIELD/'questions.jsonl')}
    selected = defaultdict(list)
    for row in read(FIELD/'case_results.json'):
        source = FIELD/row['artifact'] if 'artifact' in row else V2/row['parent_attribution']['name']
        selected[source].append(row)
    results = []
    for source,rset in selected.items():
        with np.load(source,allow_pickle=False) as f:
            names,values = f['ids'].tolist(),f['objectives']
            for row in rset:
                i = row['artifact_row']
                q = questions[row['case_id']]
                if names[i]!=q['case_id']:
                    raise ValueError('White objectives became misaligned')
                results.append({k:q[k] for k in ('case_id','family_id','arm','frame','original_first','archived_output','behavior_qualified_family')} |
                    measurement(*values[i]) | {'independent_shape_truth':None,'existing_readout_only':True})
    if len(results)!=384 or len({r['case_id'] for r in results})!=384:
        raise ValueError('Incomplete opened white sources')
    paired = defaultdict(dict)
    for row in results:
        paired[row['family_id'],row['frame']][row['arm']] = row
    pair_screen = defaultdict(list)
    for (family,frame),packet in paired.items():
        recall,copy = packet['recall'],packet['copy']
        if recall['original_first']==copy['original_first'] and recall['original_first'] in white_forms and recall['screen'] and copy['screen']:
            pair_screen[family].append(frame)
    cards_questions = {q['case_id']:q for q in lines(CARDS/'questions.jsonl')}
    card_data = []
    assets = read(OUT/'protocol.json')['analysis']['selection']['open_cards']['files']
    for name in sorted(k for k in assets if k.endswith('.npz')):
        with np.load(CARDS/name,allow_pickle=False) as f:
            z = (f['clean'].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
            rows = f['case_ids'].tolist()
        margin = logsumexp(z[:,palette['white']],axis=1)-logsumexp(z[:,palette['gray']],axis=1)
        first = z.argmax(axis=1)
        z -= z[np.arange(len(z)),first,None]
        z[np.arange(len(z)),first] = -np.inf
        logp = -np.log1p(np.exp(logsumexp(z,axis=1)))
        for i,k in enumerate(rows):
            q = cards_questions[k]
            label = q['expected'] if q['task']=='shape' else None
            card_data.append({k:q[k] for k in ('case_id','family','task','frame')} | measurement(logp[i],margin[i]) |
                {'actual_first':int(first[i]),'authored_card_shape_label':label,'independent_external_shape_truth':None,'already_exposed':True})
    if {r['case_id'] for r in card_data}!=set(cards_questions) or len(card_data)!=144:
        raise ValueError('Incomplete opened card calibration')
    def bins(rows,key):
        table = defaultdict(Counter)
        for r in rows:
            c = table[r[key]]
            c.update({'n':1,'first_p_at_least_0.99':int(r['saturated']),'pair_gap_at_most_2':int(r['pair_gap_at_most_2']),
                      'first_p_at_most_0.95':int(r['unsaturated']),'screen_pass':int(r['screen']),r['gap_bin']:1})
        return {k:dict(v) for k,v in table.items()}
    lexical = read(LEXICAL/'conclusion.json')['counts']['strict_candidate']
    save(OUT/'case_results.json',{'open_white':results,'previously_intervened_cards':card_data,'same_first_competitive_frames_by_family':dict(pair_screen)})
    save(OUT/'conclusion.json',{'open_white_by_arm':bins(results,'arm'),'already_intervened_cards_by_task':bins(card_data,'task'),
         'white_pair_frames_both_near':sum(map(len,pair_screen.values())),'white_families_both_frames_near':sum(len(v)==2 for v in pair_screen.values()),
         'open_white_shape_external_truth_missing':sum(r['arm']=='shape' for r in results),
         'old_cards_with_written_shape_answer':sum(r['authored_card_shape_label'] is not None for r in card_data),
         'known_old_cards_families':len({r['family'] for r in card_data}),
         'old_lexical_upper_without_shape_or_competition':lexical,'new_verified_families_in_examined_sources':0,'new_gpu_seconds':0})
    (OUT/'runtime.log').write_text('Compared the already opened 384 white rows and 144 card baseline rows on CPU.\n',encoding='utf-8')


def main():
    checked_dir(OUT,512*2**20,operation='白色竞争窗口开放材料容量盘点')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive)
    if not (OUT/'conclusion.json').is_file():
        analyse()
    roles = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
              SCRIPT.name:'script','runtime.log':'log','registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility'}
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in roles.items()]})
    rp = OUT/'server-receipt.json'
    receipt = read(rp) if rp.is_file() else archive.submit(RUN,manifest,'completed','开放白色竞争度与真实对照容量审计，保留饱和、形状缺测及旧题身份。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
