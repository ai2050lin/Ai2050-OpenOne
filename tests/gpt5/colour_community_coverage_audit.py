"""Inventory colour-by-colour usable same-token controls after the native green gate."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

from green_source_shape_technical import CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, save, parent_receipt, assert_closed, readback, validate_plan
from green_source_shape_behavior import OUT as BEHAVIOR
from colour_community_fixed_groups import BASE, OUT as FIXED, GRADIENT, GRAPH as WORD
from green_source_shape_preflight import COPY, SHAPE
from audit_same_colour_holdout_readiness import name_key


ATLAS=BASE/'routine-work/run-8gjenu06'
OUT=BASE/'colour_community_coverage_audit_v1'
RUN='qwen14-colour-community-coverage-audit-v1'
METHOD='qwen14-colour-community-coverage-audit.v1'
PALETTE='black blue brown gray green orange pink purple red white yellow'.split()


def stream(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(archive):
    q=archive.request(f'/runs?method={METHOD}&limit=1')
    if q['total']:
        raise ValueError('This coverage audit already exists')
    sources={FIXED:('protocol.json','questions.jsonl','fixed-groups.json','conclusion.json'),
             GRADIENT:('protocol.json','conclusion.json','frozen-groups.json'),ATLAS:('protocol.json','case_results.jsonl'),
             WORD:('protocol.json','case_results.jsonl'),COPY:('case_results.jsonl','protocol.json'),
             SHAPE:('questions.jsonl','native-answers.jsonl','protocol.json'),BEHAVIOR:('case_results.json','conclusion.json','protocol.json')}
    parents={folder.name:parent_receipt(archive,folder,names) for folder,names in sources.items()}
    if parents[FIXED.name]['status']!='current_center_verified':
        raise ValueError('Missing acquired parent')
    assert len({read(folder/'protocol.json')['acquisition']['model_snapshot'] for folder in sources})==1
    save(OUT/'centre-search.json',{'method_matches':q['total'],'parents':parents})
    plan=read(FIXED/'protocol.json')
    selection={'parents':parents,'scope':'Descriptive coverage of opened English noun questions. Do not infer independent confirmation from historical family counts.',
               'criteria':'Natural same archived token across the two question frames; for copy/recall require same exact generated sequence and EOS for opened measured rows. Exact-name shape join is only a ceiling.'}
    plan.update(title='十一种基本色的神经元候选与同词来源材料缺口',
        objective='从已测回忆、旧英文档案和形状对照盘点可支持各色下一轮的真实数据。',
        principle='分别计自然同词、参照色、形状可连接及旧归因或干预证据。',
        hypothesis='扩到其他颜色的主要材料缺口可在 GPU 前明确。',
        alternatives='大量旧色词只有首词或不同来源的词 ID，结果必须按色分层。',criteria=selection['criteria'])
    plan['analysis'].update(method_version=METHOD,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(selection),selection=selection)
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(FIXED/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    check=archive.preflight(plan)
    source=parents[FIXED.name]['run_id']
    if not any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing previous B39 coverage acquisition')
    save(OUT/'preflight.json',check)
    reg=archive.start(check,RUN,'analysis_only','保留失败的绿色门，按十一种颜色核查还有哪些原有原生场可继续。',source)
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)


def hue(text):
    value=(text or '').strip().casefold().removesuffix('.')
    return 'gray' if value=='grey' else value


def audit():
    s=read(GRADIENT/'conclusion.json')['by_color']
    output={c:{'stable_first_token_families':set(),'same_reference_stable_families':set(),'usable_shape_name_joins':set(),
         'named_b39_attribution_families':set(),'same_copy_recall_families':set(),'same_copy_recall_pairs':0,
         'same_copy_recall_strict_pairs':0,'holdout_screen':s.get(c,{}).get('holdout_screen'),'archived_same_colour_causal_group':c in ('green','gray')}
         for c in PALETTE}
    q={r['case_id']:r for r in stream(SHAPE/'questions.jsonl') if r['attribute']=='shape'}
    valid_shape={name_key(q[r['case_id']]['noun']) for r in stream(SHAPE/'native-answers.jsonl')
                  if r['case_id'] in q and r['eos'] and hue(r['output']) and hue(r['output']) not in PALETTE}
    families=defaultdict(dict)
    for r in stream(ATLAS/'case_results.jsonl'):
        if not r['lexical'] and type(r['top']) is int:
            families[r['family_id'],name_key(r['noun'])][r['frame']]=r
    output_rows=[]
    for (family,noun),v in families.items():
        if set(v)!={0,1}:
            continue
        a,b=v[0],v[1]
        color=hue(a['output'])
        if color not in output or hue(b['output'])!=color or a['top']!=b['top']:
            continue
        rec=output[color]
        rec['stable_first_token_families'].add(family)
        on_reference=all(max(r['label'])>=.60 and PALETTE[r['label'].index(max(r['label']))]==color for r in (a,b))
        if on_reference:
            rec['same_reference_stable_families'].add(family)
        if noun in valid_shape:
            rec['usable_shape_name_joins'].add(family)
        output_rows.append({'family_id':family,'noun':noun,'color':color,'cases':[a['case_id'],b['case_id']],
                            'same_reference':on_reference,'shape_by_name':noun in valid_shape})
    for r in stream(WORD/'case_results.jsonl'):
        c=r['word']
        if r['native_valid'] and r['assignment']=='name' and r['representative'] and c in output:
            output[c]['named_b39_attribution_families'].add((r['domain'],r['family']))
    pairs=defaultdict(dict)
    with (COPY/'case_results.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            if '"cohort":"discovery"' not in line:
                continue
            r=json.loads(line)
            if (r['source'],r['card']) in (('usual','empty'),('card','same')):
                pairs[r['family_id'],r['frame'],r['position']][r['source']]=r
    for (family,_,_),arms in pairs.items():
        a,b=arms['usual'],arms['card']
        c=hue(a['output'])
        if c not in output or c!=a['color'] or any(not z['eos'] or hue(z['output'])!=c for z in (a,b)) or a['generated_ids']!=b['generated_ids']:
            continue
        output[c]['same_copy_recall_families'].add(family)
        output[c]['same_copy_recall_pairs']+=1
        output[c]['same_copy_recall_strict_pairs']+=all(r['output'].strip()==c for r in (a,b))
    numeric={k:{name:len(v) if isinstance(v,set) else v for name,v in r.items()} for k,r in output.items()}
    failure=Counter((r['frame'],r['arm']) for r in read(BEHAVIOR/'case_results.json') if not r['correct'])
    save(OUT/'case_results.json',{'paired_open_noun_rows':output_rows,'latest_green_behavior_error_counts':{f'{a}/{b}':n for (a,b),n in failure.items()}})
    save(OUT/'conclusion.json',{'per_color':numeric,'gpu_seconds':0,'new_validated_communities':0,
        'fresh_same_prompt_all_layer_source_triples_by_color':dict.fromkeys(PALETTE,0)})
    print(numeric,flush=True)


def main():
    checked_dir(OUT,128*2**20,operation='十一色神经元群材料盘点')
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive)
    if not (OUT/'conclusion.json').exists():
        audit()
        (OUT/'runtime.log').write_text('Archived metadata only. No model started.\n',encoding='utf-8')
    files={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           Path(__file__).name:'script','runtime.log':'log'}
    files.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in files.items()]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else archive.submit(
        RUN,manifest,'completed','十一色资料覆盖已审计，保留缺失；全层社区尚未验证。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
