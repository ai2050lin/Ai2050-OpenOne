"""Audit archived cue/behaviour/identity gaps and prepare a CPU-only approval packet."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import softmax

from colour_coordinates_reuse import (CENTER, COLORS, MODEL, OUT as PARENT, RESULT, ROOT, RULES as FROZEN,
    SNAP, TOKEN_FILE, Center, Client, check_sealed, checked_dir, digest, file_sha, interval, lines, read, readback,
    save, validate_plan)


OUT = RESULT/'colour_lab_missing_acquisition_audit_v1'
METHOD = 'colour-lab-missing-acquisition-audit.v1'
SEED = 3607
PARENT_SHA = '33065915dfdfc74e1819fed69eda12d5d93022a0845d001968b1ab92d6499f1c'
SOURCES = {'parent': PARENT,'main':RESULT/'unaided_name_colour_memory_v1','shape':RESULT/'unaided_colour_shape_request_v1',
           'cue':RESULT/'routine-work/run-t4y61hp3','sibling':RESULT/'routine-work/run-2sm4bccw',
           'alias':RESULT/'routine-work/run-ilxzq0n5','green_white':RESULT/'routine-work/run-clei57xs',
           'identity_join':RESULT/'colour_identity_request_join_v1','material':RESULT/'fresh_flower_names_v1'}
OLD_SUFFIX = ' in a single English word.'
NEW_SUFFIX = '. One English word only.'
BUDGET = {'technical_gpu_seconds':120,'observation_gpu_seconds':480,'total_gpu_seconds':600}
AUDIT_RULES = {
    'purpose':'review missing original cue positions, deterministic generated prefixes, and openly measured cross-source physical identity controls',
    'real_cue':'native B20 post-block and B39 post-block at the actual colour/shape attribute token with original input identity, no noun punctuation or answer proxy',
    'shape':'original EOS and distinct frozen threshold; use exact prefix extendibility for the original one-basic-word colour condition; no imagined continuation',
    'identity':'physical alias per botanical family and true same-genus two-colour pair per botanical family; separate Taxon, genus, botanical family and label agreement; read executed discovery only',
    'selection':'from the 52 already paired CoDa object pairs, rank by number of original evaluation families, then fixed digest; take 24 pairs before checking their outcomes. Eval fits excluded from confirmation score. Technical hold-in uses two already seen separate fit-only pairs.',
    'plan':'retain old direct frame, replace only old long frame text after attribute token with an equal-token-length completion instruction; one version only. Capture missing cue on both; use original direct complete continuations, generate revised long only.',
    'gates':'external coordinates, original readout, numeric tolerance, effect, signs and family count unchanged. Old long-form failure and old plant behaviour remain in the archive. Candidate revised frame must pass the pre-existing thresholds on the new frozen panel.',
    'budget':BUDGET,'no_execution_approval':True,'no_GPU_or_new_model_forward':True,
}


def log(message):
    print(message,flush=True)
    with (OUT/'audit.log').open('a',encoding='utf-8') as out:
        print(datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),message,file=out,flush=True)


def centre_scan(archive):
    results = []
    terms = [('method',METHOD),('method',METHOD+'-observation-proposal')]+[('q',s) for s in
            ('真实属性词','属性请求','属性词','同类异色','同属异色','同物异名','形状','回答预算','截断')]
    for key,term in terms:
        matches = {}
        for offset in range(0,6000,200):
            page = archive.request('/runs?'+urlencode({key:term,'offset':offset,'limit':200}))
            for r in page['items']:
                p = r['plan']
                matches[r['id']]={'title':p['title'],'readouts':p['acquisition']['capture']['readouts'],
                                  'method':p['analysis']['method_version']}
            if len(matches)>=page['total'] or not page['items']:
                break
        if len(matches)!=page['total']:
            raise ValueError('search was incomplete')
        results.append({'key':key,'term':term,'total':len(matches),'matches':matches})
    save(OUT/'center-query.json',results)
    if any(r['total'] for r in results[:2]):
        raise ValueError('same exact method or proposal exists')
    return results


def parents(archive):
    needs = {'parent':('conclusion.json','freeze.json','frozen-coordinates.json','protocol.json','controls-and-counterexamples.json'),
             'main':('questions.jsonl','protocol.json','native.json','conclusion.json'),
             'shape':('questions.jsonl','native-answers.jsonl','native.json','case_results.jsonl','protocol.json','conclusion.json','output.log'),
             'cue':('questions.jsonl','native-answers.jsonl','native.json','case_results.jsonl','protocol.json','conclusion.json','output.log'),
             'sibling':('questions.jsonl','case_results.jsonl','discovery-positions.npz','protocol.json','conclusion.json'),
             'alias':('questions.jsonl','case_results.jsonl','discovery-positions.npz','protocol.json','conclusion.json'),
             'green_white':('questions.jsonl','case_results.jsonl','protocol.json','conclusion.json'),
             'identity_join':('conclusion.json','request-forks.jsonl','protocol.json'),
             'material':('conclusion.json','protocol.json')}
    checked = {}
    for role,names in needs.items():
        root = SOURCES[role]
        old = read(root/'server-receipt.json')
        if role=='parent' and old['receipt_sha256']!=PARENT_SHA:
            raise ValueError('Phase 3605 receipt has changed')
        receipt = archive.request('/runs/'+old['run_id']+'/receipt?verify=true')
        if (not receipt['readback_verified'] or receipt['archive_state']!='server_verified'
                or receipt['receipt_sha256']!=old['receipt_sha256']):
            raise ValueError(f'parent receipt changed for {role}')
        if role in ('shape','cue'):
            names = (*names,*read(root/'native.json')['files'])
        artifacts = {a['name']:a['sha256'] for a in receipt['artifacts'] if a['availability']=='uploaded'}
        files = {name:file_sha(root/name) for name in names}
        if any(artifacts.get(n)!=value for n,value in files.items()):
            raise ValueError(f'local inputs did not match {role} receipt')
        checked[role]={'run':old['run_id'],'receipt_sha256':receipt['receipt_sha256'],'artifacts':files}
        log(f'Verified {role}, {len(files)} retained source files')
    lock = read(PARENT/'freeze.json')
    if lock['rules']!=FROZEN or lock['coordinates_sha256']!=file_sha(PARENT/'frozen-coordinates.json'):
        raise ValueError('Phase 3605 frozen gates or coordinates differ')
    save(OUT/'source-verification.json',checked)
    return checked


def pairs_by_object(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row['family_id'],row['frame']
        if row['attribute'] in groups[key]:
            raise ValueError('a frame has repeated condition under one independent family')
        groups[key][row['attribute']] = row
    if any(set(v)!= {'color','shape'} for v in groups.values()):
        raise ValueError('an original condition is missing')
    return groups


def verify_positions(role, qs):
    folder = SOURCES[role]
    meta = read(folder/'native.json')
    if meta['weights']!=SNAP or not meta['exact']:
        raise ValueError('native snapshot or quantization proof changes')
    ids = set()
    cue_index = {}
    for r in qs:
        i = (r['sites'][1] if role=='cue' else r['changed_position'])
        cue_index[r['case_id']] = i
    field_groups = {}
    for name in meta['files']:
        with np.load(folder/name,allow_pickle=False) as a:
            raw_ids = a['ids'].tolist()
            if ids.intersection(raw_ids) or len(raw_ids)!=len(set(raw_ids)):
                raise ValueError('an archived row occurs twice')
            ids.update(raw_ids)
            for layer in ('after20','after39'):
                saved = a[layer]
                if saved.dtype!=np.uint16 or saved.shape!=(len(raw_ids),len(meta['positions']),5120):
                    raise ValueError('native shape or bit pattern type changed')
                if role=='cue':
                    for i,k in enumerate(raw_ids):
                        field_groups.setdefault(k,{})[layer] = saved[i,0].tobytes()
    if ids!=set(cue_index):
        raise ValueError('frozen question IDs and native IDs differ')
    groups = pairs_by_object(qs)
    table = []
    for (family,f),arms in sorted(groups.items()):
        a,b = arms['color'],arms['shape']
        i,j = (cue_index[q['case_id']] for q in (a,b))
        diffs = [k for k,(v,w) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if v!=w]
        if i!=j or diffs!=[i] or i<=a['span'][-1]:
            raise ValueError('original colour/shape pair does not change only the true attribute token')
        have = all(i in r['sites'] for r in (a,b))
        if role=='cue' and (not have or field_groups[a['case_id']]!=field_groups[b['case_id']]):
            raise ValueError('archived noun prefix differed with an attribute still to the right')
        table.append({'family':family,'frame':f,'noun':a['noun'],'cue_position':i,
            'cue_token_ids':[a['input_ids'][i],b['input_ids'][i]],'cases':[a['case_id'],b['case_id']],
            'has_B20_B39_at_cue':have,'saved_positions':a['sites']})
    return table


def behaviour(shape_questions, cue_questions):
    color_tokens = COLORS+['grey']
    shapes = {q['case_id']:q for q in shape_questions}
    path = SOURCES['shape']
    old = lines(path/'native-answers.jsonl')
    reports, examples, per_case = {}, {}, []
    for frame in (0,1):
        reports[frame] = {}
        for arm in ('color','shape'):
            rows = [r for r in old if shapes[r['case_id']]['frame']==frame and shapes[r['case_id']]['attribute']==arm]
            truncated = [r for r in rows if not r['eos']]
            ended = [r for r in rows if r['eos']]
            if len(rows)!=104 or any(len(r['generated_ids'])!=8 for r in truncated):
                raise ValueError('native original delivery or cap changed')
            words = sum(r['word'] in COLORS for r in ended)
            still_viable = [r for r in truncated if any(c.startswith(r['output'].lstrip().casefold()) for c in color_tokens)]
            report = {'rows':len(rows),'ended':len(ended),'truncated':len(truncated),'starts_usual':sum(
                r['output'].lstrip().lower().startswith(f'the usual {arm} of') for r in truncated),
                'starts_other_explanation':sum(r['output'].lstrip().lower().startswith('a common example of') for r in truncated),
                'correct_original':sum(r['correct'] for r in rows),'single_basic_original':words,
                'ended_non_empty_nonbasic':sum(bool(r['output'].strip()) and r['word'] not in COLORS for r in ended),
                'one_basic_viable_truncated':len(still_viable),'one_basic_irrevocable_upper_bound':words+len(still_viable)}
            reports[frame][arm] = report
            if frame==1:
                examples[arm]=[(r['noun'],r['output']) for r in truncated[:3]]+[
                        (r['noun'],r['output']) for r in ended[:1]]
            per_case.extend(r|{'attribute':arm,'remaining_single_basic_feasible':r in still_viable,
                         'terminal_cause':'native_eos' if r['eos'] else '8_token_cap'} for r in rows)
    pilot = {r['case_id']:r for r in cue_questions}
    eos = set(read(SOURCES['cue']/'native.json')['eos'])
    ar = lines(SOURCES['cue']/'native-answers.jsonl')
    extra = {}
    for f in (0,1):
        for arm in ('color','shape'):
            rr=[r for r in ar if pilot[r['case_id']]['frame']==f and pilot[r['case_id']]['attribute']==arm]
            extra[f'{f}/{arm}']={'n':len(rr),'at8_ended':sum(any(i in eos for i in r['generated_ids'][:8]) for r in rr),
                'at32_ended':sum(r['eos'] for r in rr),'full_correct_strict':sum(r['correct'] for r in rr),
                'full_single_basic_strict':sum(r['eos'] and r['word'] in COLORS for r in rr)}
    return {'original':reports,'separate_other_wording_budget_pilot':extra,'examples':examples},per_case


def open_rows(folder, qa=False):
    if not qa:
        discovery = re.compile(r'"cohort"\s*:\s*"discovery"')
        with (folder/'case_results.jsonl').open(encoding='utf-8') as source:
            return [row for line in source if discovery.search(line)
                    and isinstance((row := json.loads(line)).get('output'), str)]
    allowed = {r['case_id'] for r in open_rows(folder)}
    code = re.compile(r'"case_id"\s*:\s*"([^"\\]+)"')
    with (folder/'questions.jsonl').open(encoding='utf-8') as source:
        return {a.group(1):json.loads(line) for line in source if (a:=code.search(line)) and a.group(1) in allowed}


def verify_flower_positions(folder, rows):
    questions = open_rows(folder,qa=True)
    with np.load(folder/'discovery-positions.npz',allow_pickle=False) as saved:
        if set(saved['ids'])!={r['case_id'] for r in rows} or saved['positions'].shape!=(len(rows),3):
            raise ValueError('physical original real rows and pointers differ')
        for i,cid in enumerate(saved['ids']):
            q = questions[cid]
            actual = saved['positions'][i].tolist()
            if (actual!=q['landmarks'] or [q['input_ids'][j] for j in actual]!=saved['token_ids'][i].tolist()
                    or actual!=[q['entity_tokens'][-1],q['entity_tokens'][-1]+1,len(q['input_ids'])-1]):
                raise ValueError('physical original position and raw token ID do not match')
    return questions


def taxonomy():
    directory = RESULT/'flower_species_colour_v1/congeneric-alias-card'
    f = directory/'plantlst.txt'
    source = read(directory/'name-source.json')
    if file_sha(f)!=source['sha256']:
        raise ValueError('local USDA taxonomy source fingerprint changed')
    families = defaultdict(set)
    with f.open(encoding='cp1252',errors='replace',newline='') as stream:
        for r in csv.DictReader(stream):
            name = r['Scientific Name with Author'].split()
            if name and not r['Synonym Symbol'].strip() and r['Family'].strip():
                families[name[0]].add(r['Family'].strip())
    return families,source['sha256']


def physical(value):
    axes = np.array(value['centroids'])
    denom = np.log(np.array([len(a) for a in value['word_token_ids']]))
    for role in ('alias','sibling','green_white'):
        p = read(SOURCES[role]/'protocol.json')
        if p['acquisition']['model_snapshot']!=SNAP or p['analysis']['selection']['choices']!=value['word_token_ids']:
            raise ValueError('physical B39 original endpoints do not use the frozen colour word groups')
    alias_rows = []
    sibling_rows = []
    usable = {}
    for role in ('alias','sibling'):
        rows = open_rows(SOURCES[role]); qs = verify_flower_positions(SOURCES[role],rows)
        by_case = {(r['taxon'],r['frame'],r['form']):r for r in rows}
        for r in rows:
            if r['form']!='alias':
                continue
            a=by_case[r['taxon'],r['frame'],'primary']
            if a['refs']!=r['refs'] or a['expected']!=r['expected'] or a['part']!=r['part']:
                raise ValueError('alias no longer identifies same part and same independent references')
            alias_rows.append({'role':role,'family':r['family'],'taxon':r['taxon'],'frame':r['frame'],
                     'cases':[a['case_id'],r['case_id']],'names':[a['noun'],r['noun']],'expected':r['expected'],
                     'answers':[a['output'],r['output']],'both_correct':a['correct'] and r['correct']})
        if role=='sibling':
            for a in rows:
                if a['form']!='primary' or not a['peer'] or a['taxon']>a['peer']:
                    continue
                b=by_case[a['peer'],a['frame'],'primary']
                if a['family']!=b['family'] or a['genus']!=b['genus'] or a['expected']==b['expected']:
                    raise ValueError('confounded within-genus pilot pair')
                sibling_rows.append({'family':a['family'],'genus':a['genus'],'frame':a['frame'],'names':[a['taxon'],b['taxon']],
                 'true':[a['expected'],b['expected']],'answers':[a['output'],b['output']],'both_correct':a['correct'] and b['correct'],
                 'physical_refs':[qs[x['case_id']]['refs'] for x in (a,b)],'cases':[a['case_id'],b['case_id']]})
    families, taxonomy_sha = taxonomy()
    old = open_rows(SOURCES['green_white'])
    qold = open_rows(SOURCES['green_white'],qa=True)
    groups = defaultdict(list)
    for r in old:
        groups[r['family_id'],r['frame']].append(r)
    for (genus,frame),group in sorted(groups.items()):
        if len(group)!=2 or {q['expected'] for q in group}!={'green','white'}:
            raise ValueError('stored two-colour real flower contrast incomplete')
        a,b=group
        refs=[qold[r['case_id']]['references'] for r in group]
        if any(len(v)<2 for v in refs):
            raise ValueError('weaker real plant source than frozen')
        lab=[softmax((np.array(r['color_scores'])-denom)/2)@axes for r in group]
        ra,rb=[axes[COLORS.index(r['expected'])] for r in group]
        dist=lambda x,y:np.linalg.norm(x-y)
        gain=(dist(lab[0],rb)-dist(lab[0],ra)+dist(lab[1],ra)-dist(lab[1],rb))/2
        fs=sorted(families.get(genus,[]))
        usable[genus,frame]={'family':fs[0] if len(fs)==1 else None,'family_options':fs,'genus':genus,'frame':frame,
            'names':[a['noun'],b['noun']],'answers':[a['output'],b['output']],'true':[a['expected'],b['expected']],
            'cases':[a['case_id'],b['case_id']],'references':refs,'both_correct':a['correct'] and b['correct'],
            'B39_answer_own_vs_swap_delta_E76':float(gain),'noun_cue_raw_missing':True,
            'colour_mention_before_name':frame==0}
    alias_groups={k:{r['family'] for r in alias_rows if r['role']==k} for k in ('alias','sibling')}
    s0={r['family'] for r in sibling_rows}
    g0={v['family'] for v in usable.values() if v['family'] is not None}
    r0=list(usable.values())
    results = {'aliases':{'archive_with_36':len(alias_groups['alias']),'archive_with_7':len(alias_groups['sibling']),
               'deduplicated_families':len(set.union(*alias_groups.values())),
               'overlap_families':len(set.intersection(*alias_groups.values())),
               'both_correct_by_source_and_frame':{f'{key}/{f}':sum(r['role']==key and r['frame']==f and r['both_correct'] for r in alias_rows)
                                                       for key in alias_groups for f in (0,1)},
               'raw_positions':['noun end','immediate suffix','answer']},
          'same_genus':{'all_open_sibling_two_layer_families':len(s0),'old_extra_genera':len({r['genus'] for r in r0}),
               'old_extra_known_botanical_families':len(g0),'deduplicated_families_at_answer':len(s0|g0),
               'additional_answer_only_families':len(g0-s0),'unresolved_genera':sorted({r['genus'] for r in r0 if r['family'] is None}),
               'old_extra_both_correct':{str(f):sum(r['both_correct'] for r in r0 if r['frame']==f) for f in (0,1)},
               'source_sha256':taxonomy_sha}}
    for frame in (0,1):
        grams=defaultdict(list)
        for r in r0:
            if r['frame']==frame and r['family'] in g0-s0:
                grams[r['family']].append(r['B39_answer_own_vs_swap_delta_E76'])
        results['same_genus'][f'extra_answer_only_{frame}_descriptive']=interval([np.mean(v) for v in grams.values()])
    return results,{'aliases':alias_rows,'same_genus_full_early':sibling_rows,'same_genus_B39_final_only':r0}


def material(shape, main):
    from transformers import AutoTokenizer

    bools = {r['family_id']:r['stage']=='eval' for r in main if r['frame']==0}
    if file_sha(MODEL/'tokenizer.json')!=read(SOURCES['shape']/'protocol.json')['acquisition']['tokenizer_sha256']:
        raise ValueError('frozen tokenizer differs')
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    by_pair = defaultdict(list)
    for r in shape:
        by_pair[r['pair']].append(r)
    coverage = {pair:sum(bools[r['family_id']] for r in rows if r['frame']==0 and r['attribute']=='color') for pair,rows in by_pair.items()}
    order = sorted(by_pair,key=lambda key:(-coverage[key],digest([SEED,key])))
    picked = order[:24]
    tech_rows = [k for k in order if coverage[k]==0][:2]
    if set(picked)&set(tech_rows) or len(picked)!=24 or len(tech_rows)!=2:
        raise ValueError('technical and main panels overlap or fail counts')
    panels = {}
    for stage,pairs in (('technical',tech_rows),('observation',picked)):
        selected = []
        for pair in pairs:
            cooked = {}
            for original in by_pair[pair]:
                prefix = original['input_ids']
                if original['frame']==1:
                    if not original['prompt'].endswith(OLD_SUFFIX):
                        raise ValueError('unexpected original long suffix')
                    prompt=original['prompt'].removesuffix(OLD_SUFFIX)+NEW_SUFFIX
                    ids=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,
                                  add_generation_prompt=True,enable_thinking=False,return_dict=False)
                else:
                    prompt,ids=original['prompt'],prefix
                cue=original['changed_position']
                if len(ids)!=len(prefix) or ids[:cue+1]!=prefix[:cue+1] or len(ids)+8>80:
                    raise ValueError('short/patched prompt changed causal prefix or shape')
                ident = original['case_id'] if original['frame']==0 else 'suffix-3607-'+digest([original['case_id'],ids])[:18]
                row = {k:original[k] for k in ('family_id','id','noun','pair','category','reference','expected','frame','attribute')}
                cooked[original['family_id'],original['frame'],original['attribute']] = row | {'case_id':ident,
                    'source_case_id':original['case_id'],'prompt':prompt,'input_ids':ids,'token_hash':digest(ids),
                    'partitions':{'stage':stage,'prior_family':'eval' if bools[original['family_id']] else 'fit'},
                    'sites':{'noun':original['span'][-1],'cue':cue,'answer':len(ids)-1},
                    'continue_generation':stage=='observation' and original['frame']==1,'cap':8}
            for fi,fr in sorted({(family,frame) for family,frame,_ in cooked}):
                a,b=[cooked[fi,fr,k] for k in ('color','shape')]
                if [j for j,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]!=[a['sites']['cue']]:
                    raise ValueError('new prompt pair differs outside true cue token')
                selected.extend((a,b))
        panels[stage] = selected
    mainrows=panels['observation']
    test={r['family_id'] for r in mainrows if r['partitions']['prior_family']=='eval'}
    hues={r['expected'] for r in mainrows if r['family_id'] in test}
    if len(mainrows)!=192 or len(test)<32 or len(hues)<4:
        raise ValueError('minimal prospective panel below frozen capacity')
    return panels,{'available_pairs':len(by_pair),'available_old_eval_families':sum(coverage.values()),
           'pair_evaluation_coverage':dict(Counter(coverage.values())), 'selected_pairs':len(picked),
           'selected_observation_families':len({r['family_id'] for r in mainrows}),'heldout_families':len(test),
           'holdout_colours':sorted(hues),'new_long_free_answers':sum(r['continue_generation'] for r in mainrows)}


def register(archive, sources, planned):
    parent = archive.request('/runs/'+sources['parent']['run'])['plan']
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__), OUT/Path(__file__).name)
    code = file_sha(Path(__file__))
    scope = {'rules':AUDIT_RULES,'frozen_phase_3605':sources['parent']['artifacts']['freeze.json'],
                'coordinates_sha256':sources['parent']['artifacts']['frozen-coordinates.json'],
                'parents':sources,'panel_sha256':file_sha(OUT/'draft-items.private.json'),'capacity':planned}
    save(OUT/'freeze.json',scope)
    plan = parent | {'title':'固定颜色坐标的缺位、长问法 EOS、真实身份材料与最小补采的原场审计',
        'objective':'核对 32 族真属性位置的缺口，复核截断及实物异名和同类异色覆盖',
        'principle':'继续用 Phase 3605 冻结读出；同题旧 token 位、归档生成前缀、物种名与科核对。CPU 复用。',
        'hypothesis':'部分行为缺口来自长问法的起始解释性文字及 8 token 截断；新增采集应局限必要位置',
        'alternatives':'不同问法、无完整原场、来源重叠、同类默认色、套数相同但独立科不足。',
        'criteria':'记录阶段一到三确切缺测及最小计划。此次无新前向，无实际采集登记。',
        'dataset':parent['dataset']|{'revision':'archived-gaps-audit-v1'},
        'analysis':{'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(AUDIT_RULES),
                    'selection':{'scope_sha256':file_sha(OUT/'freeze.json')},
                    'required_artifact_roles':['questions','case_results','results','protocol','reproducibility','script','log']}}
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    check = archive.preflight(plan)
    save(OUT/'preflight.json',check)
    if any('same_analysis_key' in r['reasons'] for r in check['matches']) or not any(
                 r['run_id']==sources['parent']['run'] and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('exact duplicate or source acquisition anchor not found')
    reg = archive.start(check,'colour-missing-audit-'+digest(plan)[:17],'analysis_only',
                        '复用已归档数据，核对真属性位、截断和实物参照；只生成私有待审补采，不作新前向。',sources['parent']['run'])
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)
    return plan


def proposal(archive, base, panels, planned, required):
    items=panels['observation']
    plan=base|{'title':'外部色卡固定坐标的真实属性词位置最小补采 · 待审批',
               'criteria':'原色卡坐标与读出门、两问法行为门原样保留。旧长式失败保留。只拟审批，GPU 未登记。',
               'family_ids':sorted({r['family_id'] for r in items})}
    plan['dataset']=base['dataset']|{'revision':'paired-24-long-suffix-v1-draft','case_count':len(items),'content_sha256':digest(items),
             'split_manifest_sha256':digest({r['family_id']:r['partitions']['prior_family'] for r in items}),
             'exposure':'old registered CoDa families, independent of frozen codebook and consistent old fit/eval split; novel suffix only'}
    plan['acquisition']=base['acquisition']|{'inputs_sha256':digest([r['input_ids'] for r in items]),'code_sha256':file_sha(Path(__file__)),
             'generation':{'thinking':False,'greedy':True,'batch':8,'left_pad_width':80,'new_long_max_new_tokens':8,'old_short_uses_archived_answers':True},
             'capture':{'layers':[20,39],'readouts':['last actual noun token','actual changed attribute token','last prompt token'],
                        'boundary':'post-block native BF16; same model, explicit position and token checks; output/group/whole raw scores where applicable'}}
    plan['analysis']=base['analysis']|{'method_version':METHOD+'-observation-proposal',
           'selection':{'draft_items_sha256':file_sha(OUT/'draft-items.private.json'),'capacity':planned,
                        'gates':FROZEN,'behaviour_original':{'min_pairs':24,'min_correct':.65,'min_basic_eos':.85,
                                    'min_noncolour_shape_eos':.75,'margin_min_logit':.25,'positive_margin_fraction':.60,
                                    'simultaneous_margin_lower_gt_zero':True},'gpu_seconds':BUDGET,
                        'only_observational':True,'must_bind_future_runner_before_start':True}}
    validate_plan(plan)
    check=archive.preflight(plan)
    if any(set(r['reasons'])&{'same_analysis_key','same_acquisition_key'} for r in check['matches']):
        raise ValueError('draft observation exactly duplicates a previous run')
    save(OUT/'draft-protocol.private.json',plan)
    save(OUT/'draft-preflight.private.json',check)
    approval={'state':'pending_researcher_approval','preflight_id':check['preflight_id'],'budget_seconds':BUDGET,
              'roster_sha256':file_sha(OUT/'draft-items.private.json'),'plan_sha256':digest(plan),
              'phase_3605_coordinates_sha256':file_sha(PARENT/'frozen-coordinates.json'),'gates':FROZEN,
              'capacity':planned,'scientific_gaps':required,'new_GPU_started':False,'old_confirmations_and_v3_sealed':True,
              'external_participation':False}
    save(OUT/'approval-draft.json',approval)
    return approval


def finish(center,archive):
    status=read(OUT/'status.json')
    run=read(OUT/'registration.json')['id']
    types={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','audit.log':'log',
           'protocol.json':'protocol','freeze.json':'reproducibility','source-verification.json':'reproducibility',
           'center-query.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
           'draft-items.private.json':'reproducibility','draft-protocol.private.json':'protocol',
           'draft-preflight.private.json':'reproducibility','approval-draft.json':'reproducibility',
           'status.json':'reproducibility',Path(__file__).name:'script'}
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'}
                         for name,role in types.items() if (OUT/name).is_file()]})
    receipt=archive.submit(run,manifest,status['status'],'位置与截断复算、同物异名和同类异色材料审计、待审批最小补采。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('private centre receipt not verified')
    readback(center,OUT,run,receipt)
    for name in ('draft-items.private.json','case_results.json'):
        for item in receipt['artifacts']:
            if item['name']==name:
                center.request('/api/test-archive/objects/'+item['sha256'],public=True,expected=401)
    check_sealed(center)
    print(run,len(receipt['artifacts']),receipt['receipt_sha256'],flush=True)


def run(archive_only=False):
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    check_sealed(center)
    if archive_only:
        finish(center,archive)
        return
    checked_dir(OUT,128*2**20,operation='无档案颜色原场与身份缺件审计')
    if (OUT/'registration.json').is_file():
        raise ValueError('analysis is already registered')
    OUT.mkdir(parents=True,exist_ok=True)
    centre_scan(archive)
    sources=parents(archive)
    shape,main,cue=[lines(SOURCES[key]/'questions.jsonl') for key in ('shape','main','cue')]
    panels,planned=material(shape,main)
    save(OUT/'draft-items.private.json',panels)
    contract=register(archive,sources,planned)
    try:
        by_shape=verify_positions('shape',shape); by_cue=verify_positions('cue',cue)
        actual_tokens={tuple(q['input_ids']) for q in shape}
        same_provenance=sum(tuple(q['input_ids']) in actual_tokens for q in cue)
        gaps={'old_discovery_true_cue_families':len({r['family'] for r in by_cue if r['has_B20_B39_at_cue']}),
              'old_same_frame_104_true_cue_families':len({r['family'] for r in by_shape if r['has_B20_B39_at_cue']}),
              'pilot_exact_prompt_overlap':same_provenance,'old_raw_current_gate_closed':True}
        behavior,raw=behaviour(shape,cue)
        phys,plants=physical(read(PARENT/'frozen-coordinates.json'))
        diagnostics={'material':planned,'native_cue':gaps,'original_behaviour':behavior,'physical':phys,'new_model_forwards':0}
        save(OUT/'case_results.json',{'real_cue_old_20':by_cue,'shape_104_true_cue_missing':by_shape,
                'old_original_answers':raw,'physical':plants})
        approval=proposal(archive,contract,panels,planned,gaps)
        save(OUT/'conclusion.json',diagnostics|{'draft_preflight_id':approval['preflight_id'],'budget_seconds':BUDGET})
    except (ValueError,KeyError,AssertionError,OSError) as e:
        if not (OUT/'case_results.json').exists():
            save(OUT/'case_results.json',{'failure':str(e)})
        save(OUT/'conclusion.json',{'failure':str(e),'new_model_forwards':0})
        save(OUT/'status.json',{'status':'failed','reason':str(e)})
        log(f'Failure: {e}')
        finish(center,archive)
        raise
    save(OUT/'status.json',{'status':'completed','new_model_forwards':0})
    log('Archived observations audited; only a prospective observation preflight was created.')
    finish(center,archive)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-only', action='store_true')
    run(parser.parse_args().archive_only)
