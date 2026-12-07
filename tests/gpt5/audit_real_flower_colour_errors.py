"""Compare archived two-frame colour errors on real, differently coloured congeners."""

from collections import Counter, defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

from audit_frozen_colour_answer_transfer import verified
from colour_lab_missing_acquisition_audit import CENTER, OUT as PROVENANCE, SOURCES, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, open_rows, read, readback, save, validate_plan
from run_colour_lab_site_capture import BASE, assert_closed
from shared.dist_protocol.test_archive import canonical
from unaided_colour_answer_parser import interpret


OUT = BASE/'real-congener-answer-audit'
METHOD = 'real-congener-two-frame-stable-colour-errors.v1'
RUN = 'real-congener-stable-colour-errors-v1'
PARSER = Path(__file__).with_name('unaided_colour_answer_parser.py')
ROLES = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
         'audit.log':'log','preflight.json':'reproducibility','registration.json':'reproducibility',
         'source-verification.json':'reproducibility','centre-search.json':'reproducibility',PARSER.name:'script',Path(__file__).name:'script'}


def finish(center, archive):
    plan = OUT/'archive-files.json'
    save(plan, {'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in ROLES.items()]})
    state = 'failed' if 'failure' in read(OUT/'conclusion.json') else 'completed'
    receipt = archive.submit(RUN,plan,state,'双问法实物异色对的已执行真场，分开格式缺口、持续错色和同属同色。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Private archive did not verify')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(receipt['receipt_sha256'],flush=True)


def material():
    physical = read(PROVENANCE/'case_results.json')['physical']
    common = {r['family'] for r in physical['same_genus_full_early']}
    groups = {'sibling':physical['same_genus_full_early'],'green_white':physical['same_genus_B39_final_only']}
    prompt = []
    for source, pairs in groups.items():
        questions = open_rows(SOURCES[source],qa=True)
        for pair in pairs:
            for i,cid in enumerate(pair['cases']):
                q = questions[cid]
                noun = q['noun'] if 'noun' in q else pair['names'][i]
                text = {k:q[k] for k in ('prompt','input','input_ids','part') if k in q}
                prompt.append({'source':source,'case_id':cid,'family':pair['family'],'genus':pair['genus'],
                    'frame':pair['frame'],'taxon':pair['names'][i],'expected':pair['true'][i],'noun':noun,
                    'cross_panel_overlap':source=='green_white' and pair['family'] in common,
                    'real_references':(pair.get('physical_refs') or pair.get('references'))[i],**text})
    return prompt


def summarize(panel):
    species, genera = defaultdict(dict), defaultdict(dict)
    for x in panel:
        species[x['genus'],x['taxon']][x['frame']] = x
        genera[x['genus']][x['taxon'],x['frame']] = x
    stable_wrong = [list(forms.values()) for forms in species.values() if forms[0]['is_explicit_wrong']
                    and forms[1]['is_explicit_wrong'] and forms[0]['basic']==forms[1]['basic']]
    if not all(len(group)==4 for group in genera.values()):
        raise ValueError('Missing a species or a form from a paired genus')
    result = {'families':len({x['family'] for x in panel if x['family'] is not None}),'genera':len(genera),
              'species':len(species),'same_explicit_wrong_in_two_frames':len(stable_wrong),
              'same_explicit_wrong_examples':[[r['noun'],r['expected'],r['basic']] for r,_ in stable_wrong],
              'same_colour_all_four_answers':0,'both_species_correct_both_frames':0}
    for group in genera.values():
        values = {r['basic'] for r in group.values()}
        result['same_colour_all_four_answers'] += len(values)==1 and None not in values
        result['both_species_correct_both_frames'] += all(r['basic']==r['expected'] for r in group.values())
    result['frames'] = {str(f):dict(Counter(x['classification'] for x in panel if x['frame']==f)) for f in (0,1)}
    if all({r['expected'] for r in g.values()}=={'green','white'} for g in genera.values()):
        tracks = [(tuple(next(r['basic'] for r in group.values() if r['frame']==f and r['expected']=='green') for f in (0,1)),
                   tuple(next(r['basic'] for r in group.values() if r['frame']==f and r['expected']=='white') for f in (0,1)))
                  for group in genera.values()]
        same = lambda green,white: None not in green and len(set(green+white))==1
        comparisons = [same(green,white) for i,(green,_) in enumerate(tracks) for j,(_,white) in enumerate(tracks) if i!=j]
        result['different_genus_same_true_colours_control'] = {'n_comparisons':len(comparisons),
            'same_colour_all_four_rate':sum(comparisons)/len(comparisons) if comparisons else None}
    return result


def run():
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if (OUT/'conclusion.json').is_file() and (OUT/'registration.json').is_file():
        if not (OUT/'readback.json').is_file():
            finish(center,archive)
        return
    checked_dir(OUT,64*2**20,operation='已采集实物花色双问法诊断')
    history = []
    for key,term in [('method',METHOD),('q','同属异色'),('q','同类异色'),('q','表面格式'),('q','持续错色'),('q','花色')]:
        result = archive.request('/runs?'+urlencode({key:term,'limit':200}))
        if result['total']!=len(result['items']):
            raise ValueError('Centre search incomplete')
        history.append({'key':key,'term':term,'results':[r['id'] for r in result['items']]})
    if history[0]['results']:
        raise ValueError('An equivalent audit already exists')
    parent = verified(archive,SOURCES['sibling'],('questions.jsonl','case_results.jsonl','protocol.json'))
    second = verified(archive,SOURCES['green_white'],('questions.jsonl','case_results.jsonl','protocol.json'))
    audit = verified(archive,PROVENANCE,('case_results.json','conclusion.json'))
    parser = verified(archive,BASE.parent/'unaided_colour_answer_audit_v1',('protocol.json',PARSER.name))
    sha = file_sha(PARSER)
    if sha!=parser['files'][PARSER.name]:
        raise ValueError('Parser differs from frozen archival version')
    inputs = {'parent':parent,'second':second,'audit':audit,'parser':parser}
    protocol = read(SOURCES['sibling']/'protocol.json')
    plan = protocol|{'title':'真实异色同属物种 · 跨问法持续错色和格式的旧原场复算',
                     'objective':'用同属已验证异色物种检验问法之间持续错色，以及两物种合并为同一个颜色。',
                     'criteria':'仅按旧冻结解析器对已经观测的发现题作描述。分开两套来源和去重科，保留同类错色反例。'}
    plan['analysis'] = protocol['analysis']|{'method_version':METHOD,'code_sha256':file_sha(Path(__file__)),
        'scoring_sha256':sha,'selection':{'archived_sources':inputs,'parser_unchanged':True,'no_forward':True},
        'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(plan)
    items = material()
    if len(items)!=172 or len({(r['source'],r['case_id']) for r in items})!=172:
        raise ValueError('The executed panel differs from the frozen physical audit')
    OUT.mkdir(parents=True,exist_ok=True)
    for path in (Path(__file__),PARSER):
        shutil.copyfile(path,OUT/path.name)
    (OUT/'questions.jsonl').write_bytes(b''.join(canonical(q)+b'\n' for q in items))
    save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',history)
    save(OUT/'source-verification.json',inputs)
    preflight = archive.preflight(plan)
    if not any(r['run_id']==parent['run_id'] and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Original acquisition unavailable')
    save(OUT/'preflight.json',preflight)
    reg = archive.start(preflight,RUN,'analysis_only','复用两份已执行的独立实物来源，仅补齐跨问法持续错色的对照。',parent['run_id'])
    save(OUT/'registration.json',reg)
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registered plan differs')
    try:
        raw = {k:{r['case_id']:r for r in open_rows(SOURCES[k])} for k in ('sibling','green_white')}
        rows = []
        for q in items:
            r = raw[q['source']][q['case_id']]
            if q['expected']!=r['expected']:
                raise ValueError('Source reference colour changed')
            parsed = interpret(r['output'],r['eos'],q['noun'],'color')
            value = parsed['value']; wrong = value is not None and value!=q['expected']
            status = ('wrong_colour' if wrong else 'right_bare' if parsed['form']=='bare' else 'right_with_format') if value else (
                     'unresolved' if parsed['eos'] else 'truncated')
            rows.append(q|{'response':r['output'],'basic':value,'is_explicit_wrong':wrong,'classification':status,
                           'format':parsed['form'],'eos':parsed['eos'],'original_correct':r['correct']})
        main = [r for r in rows if r['source']=='sibling']
        green = [r for r in rows if r['source']=='green_white']
        extra = [r for r in green if r['family'] is not None and not r['cross_panel_overlap']]
        distinct = {}
        for r in sorted(extra,key=lambda x:digest(['family-v1',x['genus']])):
            distinct.setdefault(r['family'],r['genus'])
        save(OUT/'conclusion.json',{'main':summarize(main),'green_white_all':summarize(green),
            'green_white_disjoint_one_genus_per_resolved_family':summarize([r for r in extra if r['genus']==distinct[r['family']]]),
            'model_forwards':0,'unique_families_across_primary_and_disjoint_panel':len({r['family'] for r in main}|set(distinct))})
        save(OUT/'case_results.json',rows)
        (OUT/'audit.log').write_text('Completed CPU audit of 172 previously executed free responses.\n',encoding='utf-8')
    except Exception as e:
        save(OUT/'conclusion.json',{'failure':str(e),'model_forwards':0})
        save(OUT/'case_results.json',{'failure':str(e)})
        (OUT/'audit.log').write_text(f'CPU audit failure: {e}\n',encoding='utf-8')
        finish(center,archive)
        raise
    finish(center,archive)


if __name__=='__main__':
    run()
