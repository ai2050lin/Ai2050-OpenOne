"""Apply the already archived colour-answer parser to Phase 3609 responses, CPU only."""

from collections import Counter
from pathlib import Path
import shutil
from urllib.parse import urlencode

from colour_lab_missing_acquisition_audit import CENTER, SOURCES, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan
from run_colour_lab_site_capture import BASE, assert_closed
from unaided_colour_answer_parser import interpret


SOURCE = BASE/'observation-score-recovery'
PRIOR = BASE.parent/'unaided_colour_answer_audit_v1'
OUT = BASE/'frozen-answer-format-diagnostic'
METHOD = 'frozen-unaided-answer-parser-c3609-transfer.v1'
RUN = 'colour-lab-c3609-frozen-answer-parser-transfer-v1'
PARSER = Path(__file__).with_name('unaided_colour_answer_parser.py')


def verified(archive, folder, names):
    local = read(folder/'server-receipt.json')
    centre = archive.request('/runs/'+local['run_id']+'/receipt?verify=true')
    present = {r['name']:r['sha256'] for r in centre['artifacts'] if r['availability']=='uploaded'}
    if (centre['receipt_sha256']!=local['receipt_sha256'] or not centre['readback_verified']
            or centre['archive_state']!='server_verified' or any(file_sha(folder/n)!=present.get(n) for n in names)):
        raise ValueError('Local inputs differ from verified receipt')
    return {'run_id':centre['run_id'],'receipt_sha256':centre['receipt_sha256'],'files':{n:present[n] for n in names}}


def classify(r, outcome, suffix):
    parsed = interpret(outcome['output'],outcome['eos'],r['noun'],r['attribute'])
    expected = r['expected'] if r['attribute']=='color' else None
    value = parsed['value']
    if not parsed['eos']:
        state = 'truncated'
    elif r['attribute']=='shape':
        state = parsed['reason']
    elif value is None:
        state = 'unresolved_or_nonbasic'
    elif value!=expected:
        state = 'explicit_wrong_basic_colour'
    elif parsed['form']!='bare':
        state = 'right_colour_with_format'
    else:
        state = 'right_colour_bare'
    return {'case_id':r['case_id'],'source_case_id':r['source_case_id'],'noun':r['noun'],'family':r['family'],
            'attribute':r['attribute'],'suffix':suffix,'expected':expected,'verbatim':outcome['output'],
            'parsed':parsed,'category':state,'strict_correct':outcome['original_correct'] if expected is not None else None}


def finish(center,archive):
    types = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
             'audit.log':'log','centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
             'source-verification.json':'reproducibility',Path(__file__).name:'script',PARSER.name:'script'}
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':k,'retention':'core'} for n,k in types.items()]})
    result = read(OUT/'conclusion.json')
    receipt = archive.submit(RUN,manifest,'failed' if 'failure' in result else 'completed',
                             '用已冻结答词解析器拆分格式、实际选色和截断。既有门槛及原分不改。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Private archive is not verified')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Private readback:',receipt['receipt_sha256'],flush=True)


def run():
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if (OUT/'conclusion.json').is_file() and (OUT/'registration.json').is_file():
        if not (OUT/'readback.json').is_file():
            finish(center,archive)
        return
    checked_dir(OUT,64*2**20,operation='复用历史颜色答词解析器')
    terms = [('method',METHOD),('method','archived-unaided-colour-semantic-form-eos.v1'),('q','表面格式'),('q','截断'),('q','实质错色')]
    history = []
    for key,term in terms:
        page = archive.request('/runs?'+urlencode({key:term,'limit':200}))
        if len(page['items'])!=page['total']:
            raise ValueError('Archive search incomplete')
        history.append({'key':key,'term':term,'total':page['total'],'runs':[r['id'] for r in page['items']]})
    if history[0]['total'] or 'unaided-answer-c688be7829a61af10e4' not in history[1]['runs']:
        raise ValueError('Duplicate analysis or missing archived parser')
    inputs = {'current':verified(archive,SOURCE,('questions.jsonl','case_results.json','protocol.json','conclusion.json')),
              'parser':verified(archive,PRIOR,('protocol.json','conclusion.json',PARSER.name)),
              'old':verified(archive,SOURCES['shape'],('native-answers.jsonl',))}
    sha = file_sha(PARSER)
    if sha!=inputs['parser']['files'][PARSER.name] or sha!=read(PRIOR/'protocol.json')['analysis']['selection']['parser']:
        raise ValueError('Executable parser differs from archived frozen code')
    old = read(SOURCE/'protocol.json')
    plan = old|{'title':'无档案颜色答词 · 复用冻结解析器的跨问法格式诊断',
                'criteria':'冻结原行为门，按旧解析器分开截断、肯定色词和答词格式；仅对已暴露原题作描述。'}
    plan['analysis'] = old['analysis']|{'method_version':METHOD,'code_sha256':file_sha(Path(__file__)),
        'scoring_sha256':sha,'selection':{'sources':inputs,'diagnostic_only':True,'no_forward':True}}
    validate_plan(plan)
    OUT.mkdir(parents=True,exist_ok=True)
    for path in (Path(__file__),PARSER,SOURCE/'questions.jsonl'):
        shutil.copyfile(path,OUT/path.name)
    save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',history)
    save(OUT/'source-verification.json',inputs)
    preflight = archive.preflight(plan)
    if any('same_analysis_key' in r['reasons'] for r in preflight['matches']) or not any(
            r['run_id']==inputs['current']['run_id'] and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('No exact reusable source or duplicate CPU analysis')
    save(OUT/'preflight.json',preflight)
    registered = archive.start(preflight,RUN,'analysis_only','已冻结的格式解析器第一次复用于这批原场，不动原行为门。',inputs['current']['run_id'])
    save(OUT/'registration.json',registered)
    if registered['plan_sha']!=digest(plan):
        raise ValueError('Research registration changed')
    try:
        archived = {r['case_id']:r for r in lines(SOURCES['shape']/'native-answers.jsonl')}
        rows = read(SOURCE/'case_results.json')
        results = [classify(r,r,'short' if r['frame']==0 else 'revised_long') for r in rows]
        results.extend(classify(r,archived[r['source_case_id']]|{'original_correct':archived[r['source_case_id']]['correct']},'old_long')
                       for r in rows if r['frame']==1)
        stats = {}
        for suffix in ('short','old_long','revised_long'):
            stats[suffix] = {}
            for arm in ('color','shape'):
                group = [r for r in results if r['suffix']==suffix and r['attribute']==arm]
                if len(group)!=48 or len({r['family'] for r in group})!=48:
                    raise ValueError('The complete original paired sample is required')
                stats[suffix][arm] = {'n':len(group),'categories':dict(Counter(r['category'] for r in group)),
                    'forms':dict(Counter(r['parsed']['form'] for r in group)),
                    'strict_correct':sum(bool(r['strict_correct']) for r in group) if arm=='color' else None}
        if stats['revised_long']['color']['strict_correct']!=29 or stats['short']['color']['strict_correct']!=38:
            raise ValueError('Strict reference values changed')
        save(OUT/'case_results.json',results)
        save(OUT/'conclusion.json',{'statistics':stats,'model_forwards':0,'same_families':48,'original_gate_passed':False,
                                    'parser_sha256':sha,'old_parser_calibration_not_repeated':True})
        (OUT/'audit.log').write_text('Completed exact archival parser transfer: 288 rows from 48 reused families. No model forward.\n',encoding='utf-8')
    except Exception as e:
        save(OUT/'case_results.json',{'failure':str(e)})
        save(OUT/'conclusion.json',{'failure':str(e),'model_forwards':0})
        (OUT/'audit.log').write_text(f'CPU audit failure: {e}\n',encoding='utf-8')
        finish(center,archive)
        raise
    finish(center,archive)


if __name__=='__main__':
    run()
