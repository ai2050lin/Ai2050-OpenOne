"""Prepare the authorised offline, name-only colour pilot and formal roster review."""

from collections import Counter, defaultdict
from datetime import datetime
import csv
from io import StringIO
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from audit_frozen_colour_answer_transfer import verified
from audit_named_colour_senses import OUT as PARENT, PROSPECTS, lexicon
from audit_same_colour_holdout_readiness import FILES, GATES, MODEL, exposure_graph, name_key, tokenize
from colour_lab_missing_acquisition_audit import CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan
from run_colour_lab_site_capture import assert_closed
from unaided_colour_memory import CUES


OUT = PARENT.parent / 'same-colour-human-panel-preparation'
RUN = 'unaided-same-colour-human-panel-preparation-v1'
METHOD = 'unaided-same-colour-human-panel-preparation.v1'
APPROVED_PLAN = '人类物名自由答色补采-待审批.md'
INSTRUCTION = 'For each name, write the one color you think is usual. If it has no usual color or you do not know it, type that in your own words.'
PILOT_NAMES = ('banana', 'broccoli', 'carrot', 'cherry', 'coal', 'corn', 'crow', 'flamingo',
               'grape', 'lemon', 'milk', 'pumpkin', 'raven', 'snow', 'tire', 'tomato')
APPROVAL_TEXT = '请自动完成审批，然后继续完成后续任务'


def log(message):
    stamp = datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds')
    print(stamp, message, flush=True)
    with (OUT/'runtime.log').open('a', encoding='utf-8') as stream:
        print(stamp, message, file=stream, flush=True)


def preflight(archive):
    source = verified(archive, PARENT, ('case_results.json','conclusion.json','questions.jsonl','protocol.json',APPROVED_PLAN))
    queries = []
    for field, value in (('method',METHOD),('q','人类补采'),('q','自由答色'),('q','人类色票'),('q','问卷试填')):
        entries = []
        offset = 0
        while True:
            page = archive.request('/runs?' + urlencode({field:value,'offset':offset,'limit':200}))
            entries.extend({'run_id':r['id'],'state':r['state'],'method':r['plan']['analysis']['method_version']}
                           for r in page['items'])
            offset += len(page['items'])
            if not page['items'] or offset >= page['total']:
                break
        if len({r['run_id'] for r in entries}) != page['total']:
            raise ValueError('Incomplete center search')
        queries.append({'field':field,'term':value,'matches':entries})
    if queries[0]['matches']:
        raise ValueError('Preparation already registered')
    save(OUT/'centre-search.json', {'source':source,'queries':queries})
    parent = read(PARENT/'protocol.json')
    if file_sha(MODEL/'tokenizer.json') != parent['acquisition']['tokenizer_sha256']:
        raise ValueError('Frozen tokenizer changed')
    approval = {
        'source':'user instruction in this conversation', 'verbatim':APPROVAL_TEXT,
        'approved_plan_sha256':source['files'][APPROVED_PLAN], 'parent_run':source['run_id'],
        'scope':{'pilot_existing_items':16,'pilot_people_max':12,'first_names_max':192,'reserve_names_max':48,
                 'valid_votes_per_name':40,'formal_people_max_at_full_batch':200,'paid_spend_authorized':False,
                 'collection_channel':'controlled invitation and private reply', 'old_model_gates':GATES,
                 'public_participation':False,'sealed_confirmations_accessed':False},
    }
    save(OUT/'authorization.json', approval)
    selection = {'authorization_sha256':file_sha(OUT/'authorization.json'),'parent':source,
                 'pilot_existing_exposed_names':PILOT_NAMES,'prompt':INSTRUCTION,'formal_is_unfrozen':True,
                 'no_human_or_model_data_in_this_stage':True}
    parent.update(title='无档案颜色 · 已批准人类补采的试填准备与题单预审',
                  objective='完成裸物名离线试填入口、分派验证和候选扩展，定位真实人类资料的输入前置条件。',
                  principle='复用已公开旧名作试填，历史暴露和冻结分词筛查给出待审核候选。纯工程验证与真实色票隔离。',
                  hypothesis='可在保持原评分门与锁箱状态的前提下准备盲采和追溯材料。',
                  alternatives='私有招募渠道或独立复核不可用，或新题数量仍不足以支持正式材料门。',
                  criteria='核对试填入口和区组覆盖，保留待审核题名及原因，真实色票和模型前向分别登记。')
    parent['analysis'].update(method_version=METHOD, code_sha256=file_sha(Path(__file__)),
                              selection=selection, scoring_sha256=digest(selection))
    validate_plan(parent)
    save(OUT/'protocol.json', parent)
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(PARENT/APPROVED_PLAN,OUT/'approved-original-plan.md')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check = archive.preflight(parent)
    if not any(r['run_id'] == source['run_id'] and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing link to previous acquisition')
    save(OUT/'preflight.json', check)
    reg = archive.start(check, RUN, 'analysis_only', '沿用用户批准方案，登记 CPU 招募准备与物名预筛。',source['run_id'])
    if reg['plan_sha'] != digest(parent):
        raise ValueError('Registered protocol differs')
    save(OUT/'registration.json',reg)


def formal_distribution():
    circle = list(range(8))
    schedule = []
    for turn in range(7):
        for a,b in zip(circle[:4],reversed(circle[4:])):
            schedule.extend([sorted((a+1,b+1))] * (6 if turn < 5 else 5))
        circle = [circle[0],circle[-1],*circle[1:-1]]
    assert len(schedule) == 160
    assert Counter(k for r in schedule for k in r) == {i:40 for i in range(1,9)}
    assert len(set(map(tuple,schedule)))==28
    return schedule


def review_prospects():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    primary, _, attrs, old, old_senses, old_parents, old_tails = exposure_graph()
    index, senses = lexicon()
    known = read(PARENT/'conclusion.json')['priority_buckets']
    previous = {n for bucket in known for n in bucket['mechanical_disjoint_prospects']}
    categories = {'05','06','13','17','20','27'}
    evidence = []
    for name in sorted({name_key(s) for s in PROSPECTS.replace('\n','').split(',')} - {''}):
        noun = name.replace(' ','_')
        sid = primary.get(noun)
        category, parents = attrs.get(sid,(None,()))
        excluded = []
        layout = None
        senses_of_name = index.get(noun,())
        aliases = senses.get(sid,{}).get('synonyms',[])
        family = {f'lemma:{s}' for s in aliases} | {f'parent:{p}' for p in parents} | {f'sense:{sid}'}
        if category not in categories:
            excluded.append('primary_sense_not_in_physical_categories')
        if name in old or set(aliases) & old:
            excluded.append('historical_exact_or_alias')
        if not parents or sid in old_senses or set(parents)&old_parents or name.split()[-1] in old_tails:
            excluded.append('historical_family_or_no_direct_parent')
        if any(re.search(rf'\b{re.escape(c)}\b',name) for c in CUES):
            excluded.append('name_contains_colour_cue')
        if not excluded:
            layout = tokenize(tokenizer,name)
            if not layout or layout[0][0] != layout[1][0]:
                excluded.append('layout_unsuitable')
        evidence.append({'name':name,'category':category,'sense':sid,'gloss':senses.get(sid,{}).get('gloss',''),
                         'parent_ids':parents,'aliases':aliases,'family_keys':sorted(family),'two_frame_layout':layout,
                         'other_senses':[{'id':s,'gloss':senses[s]['gloss']} for s in senses_of_name if s!=sid],
                         'previous_priority':name in previous,'exclusions':excluded})

    def order(row):
        category = row['category']
        length = row['two_frame_layout'][0][0]
        ranks = {('05',1):0,('05',2):1,('06',1):2,('06',2):3}
        fallback = 4 if category == '05' else 5
        return ranks.get((category,length),fallback), not row['previous_priority'], len(row['other_senses']), row['name']

    pool = sorted((r for r in evidence if not r['exclusions']),key=order)
    grouped = defaultdict(list)
    used = set()
    shortlist = []
    for row in pool:
        family = set(row['family_keys'])
        if family & used:
            row['exclusions'].append('shares_lexical_family_with_preferred_prospect')
            continue
        used |= family
        category, n = row['category'],row['two_frame_layout'][0][0]
        grouped[category,n].append(row['name'])
        shortlist.append(row)
    return evidence,shortlist,grouped


PILOT_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Object naming study practice</title>
<style>body{font:1rem/1.5 system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem} [hidden]{display:none!important} button,input{font:inherit;padding:.4rem} label{display:block;margin:.75rem 0} #object{font-size:1.6rem} #status{min-height:1.5em}</style></head>
<body><h1>Object naming study practice</h1>
<section id="intro"><p>This voluntary practice takes about 10 minutes. You can stop by closing the page. This file does not send your answers anywhere. Return your answer file only to your study contact. Please do not include personal details, look up answers, or use an assistant.</p>
<p id="instructions"></p>
<label for="code">Practice code from your study contact</label><input id="code" pattern="P(0[1-9]|1[0-2])" maxlength="3" autocomplete="off">
<label><input id="consent" type="checkbox"> I am an adult, I use everyday American English, and I agree to take part.</label><button id="start">Begin</button></section>
<section id="quiz" hidden><p id="step"></p><form id="answer-form"><label id="object" for="answer"></label>
<input id="answer" required maxlength="120" autocomplete="off" spellcheck="false"><button>Next</button></form></section>
<section id="done" hidden><p>Practice complete. Save the answers and return them only to your study contact.</p><button id="save">Save answer file</button></section>
<p id="status" role="status"></p>
<script>
const PILOT = __PILOT__;
const get = id => document.getElementById(id);
const code = get('code'), field = get('answer'), status = get('status');
const answers = [];
let session, prompts;
get('instructions').textContent = PILOT.instruction;

function nextQuestion() {
  const position = answers.length;
  if (position === prompts.length) {
    get('quiz').hidden = true;
    get('done').hidden = false;
    get('save').focus();
    return;
  }
  get('step').textContent = 'Item ' + (position + 1) + ' of ' + prompts.length;
  get('object').textContent = prompts[position];
  field.value = '';
  field.focus();
}

get('start').addEventListener('click', () => {
  if (!get('consent').checked || !Object.hasOwn(PILOT.by_code, code.value.trim().toUpperCase())) {
    status.textContent = 'Use the practice code from your study contact and confirm participation.';
    return;
  }
  status.textContent = '';
  session = code.value.trim().toUpperCase();
  prompts = PILOT.by_code[session];
  get('intro').hidden = true;
  get('quiz').hidden = false;
  nextQuestion();
});

get('answer-form').addEventListener('submit', event => {
  event.preventDefault();
  if (get('quiz').hidden || !field.value.trim()) return;
  answers.push({name:prompts[answers.length],response:field.value.trim()});
  nextQuestion();
});

get('save').addEventListener('click', () => {
  const data = {schema:PILOT.schema, pilot_id:PILOT.id, practice_code:session, consent:true, answers};
  const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'colour-practice-' + session + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
});
</script></body></html>'''


def build():
    from random import Random

    log('Checking the 16 previously exposed pilot items and preparing the offline form.')
    open_names = {r['noun'] for r in lines(FILES['main'][0]/'questions.jsonl')}
    assert set(PILOT_NAMES) <= open_names
    pilot = {'schema':'unaided_name_colour_pilot_response.v1', 'instruction':INSTRUCTION,
             'id':'unaided-name-colour-pilot-v1','by_code':{}}
    for i in range(1,13):
        pilot['by_code'][f'P{i:02}'] = Random(364000+i).sample(PILOT_NAMES,len(PILOT_NAMES))
    save(OUT/'pilot-design.json',pilot)
    (OUT/'pilot.html').write_text(PILOT_HTML.replace('__PILOT__',json.dumps(pilot)),encoding='utf-8')
    save(OUT/'formal-balanced-assignment-template.json',{'start_only_after_pilot_and_roster_review':True,
         'main_24_item_blocks_per_session':formal_distribution(),'reserve_only_if_needed_new_sessions':40,
         'reserve_24_item_blocks_per_session':[[1,2]]*40,'no_candidate_names_fixed':True})

    log('Screening the approved lexical pool across the adjacent physical categories.')
    evidence,shortlist,grouped = review_prospects()
    content = StringIO()
    rows = csv.writer(content,delimiter='\t',lineterminator='\n')
    rows.writerow(('name','category','noun_tokens_both_frames','sense','gloss','surface_colour_scope',
                   'independent_review_1','independent_review_2','review_reason'))
    for r in shortlist:
        rows.writerow((r['name'],r['category'],r['two_frame_layout'][0][0],r['sense'],r['gloss'],'','','',''))
    (OUT/'formal-candidate-review.tsv').write_text(content.getvalue(),encoding='utf-8')
    save(OUT/'case_results.json',{'candidate_prescreen':evidence,'shortlist':[r['name'] for r in shortlist]})
    save(OUT/'conclusion.json',{'approved':True,'pilot_capacity_people':12,'pilot_items':16,
         'candidates_checked':len(evidence),'mechanical_review_candidates':len(shortlist),
         'bucket_counts':{f'{cat}/{n}':len(names) for (cat,n),names in grouped.items()},
         'real_participants':0,'real_votes':0,'material_gate_families':0,'material_gate_pairs':0,
         'formal_roster_frozen':False,'model_forwards':0,'gpu_seconds':0,
         'next_dependency':'a controlled invitation and private return channel plus independent reviewers',
         'external_participation':False})
    log(f'Prepared offline pilot and {len(shortlist)} names for independent review. No ballots collected.')


def finish(center,archive):
    assert (OUT/'pilot-qa.json').is_file()
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol','runtime.log':'log',Path(__file__).name:'script'}
    extras = ('authorization.json','approved-original-plan.md','centre-search.json','preflight.json',
              'registration.json','pilot-design.json','pilot.html','pilot-qa.json',
              'formal-balanced-assignment-template.json','formal-candidate-review.tsv','执行与回收说明.md')
    files.update(dict.fromkeys(extras,'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'} for name,role in files.items()]})
    receipt = archive.submit(RUN,manifest,'completed','完成已批准的私有试填和题库准备。真实采集等待受控渠道和复核人员。')
    assert receipt['readback_verified'] and receipt['archive_state']=='server_verified'
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],len(receipt['artifacts']),flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','archive'))
    args = parser.parse_args()
    checked_dir(OUT,96*2**20,operation='裸物名人类补采的私有准备')
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if args.stage == 'archive':
        finish(center,archive)
        return
    if not (OUT/'registration.json').exists():
        preflight(archive)
    if not (OUT/'conclusion.json').exists():
        build()


if __name__ == '__main__':
    main()
