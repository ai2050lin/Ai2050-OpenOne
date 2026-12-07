"""Join executed congener contrasts to real aliases without opening protected rows."""

from collections import defaultdict
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode

from audit_frozen_colour_answer_transfer import verified
from colour_lab_missing_acquisition_audit import CENTER, SOURCES, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, open_rows, read, readback, save, validate_plan
from run_colour_lab_site_capture import BASE, assert_closed
from shared.dist_protocol.test_archive import canonical


PAIR = BASE/'real-congener-answer-audit'
NAMING = BASE.parent/'routine-work/run-5pdupgy3'
OUT = BASE/'real-congener-alias-join'
METHOD = 'executed-real-congener-alias-four-names-intersection.v1'
RUN = 'real-congener-alias-four-names-join-v1'


def words(text):
    return set(re.findall('[a-z]+',text.casefold()))


def material(cases):
    by_role = {k:open_rows(SOURCES[k]) for k in ('sibling','alias')}
    questions = {k:open_rows(SOURCES[k],qa=True) for k in by_role}
    pair_taxa = {r['taxon'].casefold() for r in cases}
    naming = [r for r in open_rows(NAMING,qa=True).values() if r['task']=='recall' and r['mode']=='latin' and r['part']=='flower']
    inventory = {'real_two_frame_pairs':len({(r['source'],r['genus']) for r in cases}),
                 'other_source_recall_species_overlap':len({r['noun'].casefold() for r in naming}&pair_taxa)}
    joined = []
    for role,rows in by_role.items():
        primary = {(r['taxon'],r['frame']):r for r in rows if r['form']=='primary'}
        for alias in rows:
            if alias['form']!='alias' or alias['taxon'].casefold() not in pair_taxa:
                continue
            main = primary[alias['taxon'],alias['frame']]
            old = [r for r in cases if r['taxon'].casefold()==alias['taxon'].casefold()]
            if {r['expected'] for r in old}!={main['expected']} or alias['expected']!=main['expected'] or alias['part']!=main['part']:
                raise ValueError('A congener and its aliases have different physical references')
            qp,qa = (questions[role][r['case_id']] for r in (main,alias))
            if qp['refs']!=qa['refs'] or not (main['eos'] and alias['eos']):
                raise ValueError('A matching real name no longer points to the same evidence or completed answer')
            pos = [q['entity_tokens'] for q in (qp,qa)]
            pieces = [[q['input_ids'][p] for p in q['entity_tokens']] for q in (qp,qa)]
            shared_words = sorted(words(main['noun'])&words(alias['noun']))
            peer = [r for r in cases if r['genus']==alias['genus'] and r['taxon']!=alias['taxon'] and r['frame']==alias['frame'] and r['source']=='sibling']
            joined.append({'source':role,'taxon':alias['taxon'],'genus':alias['genus'],'family':alias['family'],'frame':alias['frame'],
                'expected':main['expected'],'name':[main['noun'],alias['noun']],'answer':[main['output'],alias['output']],
                'cases':[main['case_id'],alias['case_id']],'tokens':pieces,'positions':pos,'shared_words':shared_words,
                'same_token_length':len(pieces[0])==len(pieces[1]),'aliases_without_latin_genus':not any(
                    alias['genus'].casefold() in words(r['noun']) for r in (main,alias)),
                'same_reference':True,'nominal_peer':[{k:r[k] for k in ('taxon','response','expected','case_id')} for r in peer]})
    for role in by_role:
        inventory[role+'_overlap_species'] = len({r['taxon'] for r in joined if r['source']==role})
    pairs = defaultdict(set)
    for row in joined:
        pairs[row['genus'],row['frame']].add(row['taxon'])
    inventory['four_name_pairs_with_alias_endpoint_for_both_species'] = len({g for (g,f), taxa in pairs.items()
                                if len(taxa)==2 and len(pairs.get((g,1-f),set()))==2})
    inventory['matched_no_shared_word_and_equal_token_length_species'] = len({r['taxon'] for r in joined
                                if not r['shared_words'] and r['same_token_length'] and r['aliases_without_latin_genus']})
    return inventory,joined


def run():
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if (OUT/'readback.json').is_file():
        return
    checked_dir(OUT,64*2**20,operation='同属异色及真实别名的原题交集')
    history = []
    for key,term in [('method',METHOD),('q','双名'),('q','同属异色'),('q','词形'),('q','异名'),('q','辨名')]:
        page = archive.request('/runs?'+urlencode({key:term,'limit':200}))
        if page['total']!=len(page['items']):
            raise ValueError('Archive search incomplete')
        history.append({'key':key,'term':term,'runs':[r['id'] for r in page['items']]})
    if history[0]['runs']:
        raise ValueError('An equivalent join is already registered')
    names = ('questions.jsonl','case_results.jsonl','protocol.json')
    source = {key:verified(archive,SOURCES[key],names) for key in ('sibling','alias')}
    source['phase3612'] = verified(archive,PAIR,('questions.jsonl','case_results.json','conclusion.json','protocol.json'))
    source['original_naming'] = verified(archive,NAMING,names)
    template = read(PAIR/'protocol.json')
    plan = template|{'title':'已测真实别名能否补齐同属异色物种的四名称对照',
        'objective':'对齐同一物种与同一花色的真实别名，对照显式共享词、原生 token 和所问部位。',
        'criteria':'实测交集使用精确物种和双问法。四名称要求两个异色物种的主名及别名两式均已实测。历史现成样本只作描述。'}
    plan['analysis'] = template['analysis']|{'method_version':METHOD,'code_sha256':file_sha(Path(__file__)),
        'scoring_sha256':digest(['exact taxon, flower, identical physical reference, two frames, equal native token length, literal shared word']),
        'selection':{'verified_sources':source,'no_forward':True}}
    validate_plan(plan)
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(Path(__file__),OUT/Path(__file__).name)
    shutil.copyfile(PAIR/'questions.jsonl',OUT/'questions.jsonl')
    save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',history)
    save(OUT/'source-verification.json',source)
    preflight = archive.preflight(plan)
    if not any(r['run_id']==source['phase3612']['run_id'] and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Exact parent acquisition is missing')
    save(OUT/'preflight.json',preflight)
    reg = archive.start(preflight,RUN,'analysis_only','只核对已实测别名与同属异色原场的交集，保留无交集和分词失配。',source['phase3612']['run_id'])
    save(OUT/'registration.json',reg)
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registered plan differs')
    try:
        inventory,rows = material(read(PAIR/'case_results.json'))
        save(OUT/'case_results.json',rows)
        save(OUT/'conclusion.json',{'coverage':inventory,'model_forwards':0,'original_behaviour_gate_changed':False})
        status = 'completed'
    except Exception as e:
        inventory = {'failure':str(e)}
        save(OUT/'conclusion.json',inventory)
        save(OUT/'case_results.json',[])
        status = 'failed'
    (OUT/'audit.log').write_bytes(canonical(inventory)+b'\n')
    roles = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
             'audit.log':'log','centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
             'source-verification.json':'reproducibility',Path(__file__).name:'script'}
    save(OUT/'archive-files.json',{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in roles.items()]})
    receipt = archive.submit(RUN,OUT/'archive-files.json',status,'公开于私有档案的原场对齐，补齐真实名字可用样本数及严对照缺件。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Archive receipt incomplete')
    readback(center,OUT,RUN,receipt)
    for row in receipt['artifacts']:
        if row['name']=='case_results.json' and status=='completed':
            center.request('/api/test-archive/objects/'+row['sha256'],public=True,expected=401)
    assert_closed(center)
    print(inventory,receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    run()
