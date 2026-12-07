"""Local CPU audit of same-token colour answers with different external references."""

from collections import Counter, defaultdict
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest

from audit_frozen_colour_answer_transfer import verified
from colour_coordinates_reuse import COLORS, RULES, interval, lens, normal_votes, trigrams, unbits, weights
from colour_lab_missing_acquisition_audit import CENTER, PARENT, SOURCES, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, lines, read, readback, save, validate_plan
from run_colour_lab_site_capture import BASE, assert_closed
from shared.dist_protocol.test_archive import canonical
from unaided_colour_answer_parser import interpret


CURRENT = BASE/'observation-score-recovery'
OUT = BASE/'same-colour-answer-paths'
METHOD = 'unaided-same-answer-reference-discordance.v1'
RUN = 'unaided-same-colour-answer-paths-v1'
LAYERS = ('B20','B39')
SITES = ('noun','cue','answer')
OFFSETS = {'current':{'noun':1,'cue':3,'answer':4},'main':{'noun':1,'answer':3},'cue_pilot':{'noun':0,'cue':1,'answer':3}}
FROZEN = {
    'primary_panel':'Phase 3609 exact same complete bare English basic colour and same entire generated token sequence. One correct and one wrong against independent CoDa typical colour, different family. Same prompt frame, category, name token span length, total length, and all sampled token positions. Category and names are not interventions.',
    'matching':'Disjoint families per panel and frame, greedy on low degrees and highest lexical similarity; tie break SHA. Inputs and outputs may be historically exposed. No use of activation or scores for matching. No pooling across frames and sources.',
    'sensitivity':'As primary, allow names with one terminal punctuation under previously frozen answer parser (same actual token sequence still required); also report relaxed matching when category and exact output remain fixed but token lengths can vary. Record all names and the differences; cannot use relaxed results to pass strict evidence gates.',
    'measurement':'Qwen3-14B BF16 post-block B20, B39 at last noun token, real colour cue, last prompt token. Phase 3605 native RMSNorm/unembedding, log-mean-exp each label and softmax T=2 when using Lab. The same two labels shared-uttered c and wrong-row human reference t are used on both sides. D=(z_c-z_t)_right - (z_c-z_t)_wrong. Compare static embedding, category, char-trigram and overall priors fit separately from matched families. No imputation.',
    'evidence_gate':'Per primary frame/rule at least 12 disjoint pairs and two emitted colours; sign test for D and D-minus each baseline, <=.05/60 across 2 frames × 6 cells × 5 tests and mean positive. Bootstrap and signs descriptive outside primary. Earliest supported observed site is not origin; effects conditional on already observed output only.',
    'counterexamples':'Include unmatched families, nonbasic outputs, missing sites, failed numeric check, reverse and zero effects. Preserve all raw object hashes and offsets rather than duplicate original arrays. Original Phase 3609 scientific status remains unchanged.',
}


def panels(archive):
    lookup = {'current':CURRENT,'main':SOURCES['main'],'cue_pilot':SOURCES['cue']}
    source = {}
    for key,folder in lookup.items():
        if key=='current':
            names = ('questions.jsonl','case_results.json','native-answers.json','native-field.npz','protocol.json')
        else:
            names = ('questions.jsonl','native-answers.jsonl','native.json','protocol.json',*read(folder/'native.json')['files'])
        source[key] = verified(archive,folder,names)
    return lookup,source


def candidate_rows(paths):
    cases = {}
    missing = []
    for panel,root in paths.items():
        qs = lines(root/'questions.jsonl')
        if panel=='current':
            answers = {r['case_id']:r for r in read(root/'case_results.json')}
        else:
            answers = {r['case_id']:r for r in lines(root/'native-answers.jsonl')}
        rows = []
        for q in qs:
            if q.get('attribute','color')!='color':
                continue
            cid = q['case_id']; a = answers[cid]
            parsed = interpret(a['output'],a['eos'],q['noun'],'color')
            if parsed['form'] not in ('bare','punctuation') or parsed['value'] is None or not a['generated_ids']:
                missing.append({'panel':panel,'case_id':cid,'noun':q['noun'],'verb':a['output'],'reason':parsed['reason'],
                                'attribute_site_missing':panel=='main'})
                continue
            positions = {s:(q['sites'][s] if panel=='current' else q['sites'][i]) for s,i in OFFSETS[panel].items()}
            if positions['answer']!=len(q['input_ids'])-1 or positions['noun']!=q['span'][-1] or (
                    'cue' in positions and not positions['noun']<positions['cue']<positions['answer']):
                raise ValueError('Raw landmark does not match the actual position')
            rows.append({'panel':panel,'case_id':cid,'family':q['family_id'],'object':q['id'],'frame':q['frame'],
                         'noun':q['noun'],'expected':q['expected'],'reference':q['reference'],'category':q['category'],
                         'form':parsed['form'],'emitted':parsed['value'],'output':a['output'],'out_ids':a['generated_ids'],
                         'correct':parsed['value']==q['expected'],'span':q['span'],'positions':positions,
                         'position_ids':{s:q['input_ids'][j] for s,j in positions.items()}})
        cases[panel] = rows
    return cases,missing


def similarity(a,b):
    x,y = trigrams(a),trigrams(b)
    return len(x&y)/max(1,len(x|y))


def match(rows, strict, punctuation):
    groups = defaultdict(lambda:[[],[]])
    for q in rows:
        if not punctuation and q['form']!='bare':
            continue
        key = (tuple(q['out_ids']),q['category'])
        if strict:
            key += (len(q['span']),tuple(q['positions'].items()))
        groups[key][int(q['correct'])].append(q)
    edges = [(r,w) for off,on in groups.values() for r in on for w in off if r['family']!=w['family']]
    degree = Counter(q['family'] for e in edges for q in e)
    order = sorted(edges,key=lambda e:(degree[e[0]['family']]+degree[e[1]['family']],-similarity(e[0]['noun'],e[1]['noun']),
                                      digest(['matched-v1',e[0]['case_id'],e[1]['case_id']])))
    picked,used = [],set()
    for r,w in order:
        if r['family'] in used or w['family'] in used:
            continue
        picked.append((r,w))
        used.update((r['family'],w['family']))
    return picked,len(edges),used,Counter(len(val[0])>0 and len(val[1])>0 for val in groups.values())[True]


def native_data(panel,folder,items,params,value):
    coords = OFFSETS[panel]
    lookup = {q['case_id']:q for q in items}
    archived = (read(folder/'native-answers.json') if panel=='current' else lines(folder/'native-answers.jsonl'))
    native = {q['case_id']:q for q in archived}
    groups = value['word_token_ids']; offsets = np.log([len(g) for g in groups])
    files = ['native-field.npz'] if panel=='current' else read(folder/'native.json')['files']
    out = {}
    for name in files:
        with np.load(folder/name,allow_pickle=False) as z:
            have = z['ids'].tolist()
            ids = [(i,cid) for i,cid in enumerate(have) if cid in lookup]
            if not ids:
                continue
            ix = [i for i,_ in ids]
            m = {b:lens(unbits(z['after'+b[1:]][ix]),*params,groups) for b in LAYERS}
            embed = z['embed'][ix] if panel=='current' else z['embed'][ix,coords['noun']]
            static = {'static_last':lens(unbits(embed),*params,groups),'static_mean':lens(z['span_mean'][ix],*params,groups)}
            for j,(i,cid) in enumerate(ids):
                q = lookup[cid]
                if panel=='current' and any(z['positions'][i,k]!=q['positions'][s] or z['token_ids'][i,k]!=q['position_ids'][s]
                                            for s,k in coords.items()):
                    raise ValueError('Saved raw token identity differs')
                direct = np.asarray(native[cid]['scores'])
                ref = m['B39'][j,coords['answer']]
                q['numeric'] = {'group_error':float(np.max(abs(direct-ref))),'group_top_same':bool(direct.argmax()==ref.argmax()),
                                'group_error_pass':bool(np.max(abs(direct-ref))<=RULES['numeric']['max_group_logit_error'])}
                q['raw_pointer'] = {'file':name,'row':i,'site_slots':coords,'boundary':'native BF16 post-block'}
                q['logmeangroup'] = {f'{b}/{s}':(m[b][j,k]-offsets).tolist() for b in LAYERS for s,k in coords.items()}
                q['static_logmeangroup'] = {k:(v[j]-offsets).tolist() for k,v in static.items()}
                out[cid] = q
    if set(out)!=set(lookup):
        raise ValueError('Matched archival cases lack native field rows')
    return out


def baselines(q,donors,excluded):
    pool = [r for r in donors if r['family_id'] not in excluded and 1-r['frame']==q['frame']]
    votes = {r['id']:normal_votes({'human_votes':r['reference']}) for r in pool}
    category = [votes[r['id']] for r in pool if r['category']==q['category']]
    close = sorted(pool,key=lambda r:(-similarity(q['noun'],r['noun']),r['noun']))[:5]
    controls = {'category':np.mean(category or list(votes.values()),axis=0),'trigram':np.mean([votes[r['id']] for r in close],axis=0)}
    return {k:(2*np.log(np.maximum(v,.01))).tolist() for k,v in controls.items()} | q['static_logmeangroup']


def evaluate(pairs,donors,centres):
    rows = []
    for r,w in pairs:
        c,t = (COLORS.index(x) for x in (r['emitted'],w['expected']))
        excluded = {r['family'],w['family']}

        def margin(vector):
            return float(vector[c]-vector[t]) if isinstance(vector,np.ndarray) else vector[c]-vector[t]

        rb,wb = (baselines(q,donors,excluded) for q in (r,w))
        ctrl = {k:margin(rb[k])-margin(wb[k]) for k in rb}
        m = {}
        for key,values in r['logmeangroup'].items():
            rv,wv = values,w['logmeangroup'][key]
            target = centres[c]
            m[key] = {'right_margin':margin(rv),'wrong_margin':margin(wv),'D':margin(rv)-margin(wv),
                      'right_DeltaE_to_shared':float(np.linalg.norm(softmax(np.asarray(rv)/2)@centres-target)),
                      'wrong_DeltaE_to_shared':float(np.linalg.norm(softmax(np.asarray(wv)/2)@centres-target))}
        rows.append({'right':r,'wrong':w,'matching_trigram_jaccard':similarity(r['noun'],w['noun']),
                     'measurements':m,'controls':ctrl,'numeric_pass':all(q['numeric']['group_error_pass'] and q['numeric']['group_top_same'] for q in (r,w))})
    return rows


def stats(rows):
    if not rows:
        return {}
    keep = [r for r in rows if r['numeric_pass']]
    by_site = {}
    for k in rows[0]['measurements']:
        d = [r['measurements'][k]['D'] for r in keep]
        tests = {}
        for b in rows[0]['controls']:
            tests[b] = [x-r['controls'][b] for x,r in zip(d,keep,strict=True)]
        tests['unadjusted'] = d
        out = {}
        for name,v in tests.items():
            signs = [x>0 for x in v if x!=0]
            out[name] = {'interval':interval(v),'positive':sum(signs),'negative':len(signs)-sum(signs),
                         'positive_sign_p':float(binomtest(sum(signs),len(signs),alternative='greater').pvalue) if signs else 1.0}
        colours = len({r['right']['emitted'] for r in keep})
        by_site[k] = {'pairs':len(keep),'emitted_colours':colours,'tests':out,
                      'meets_evidence_threshold':len(keep)>=12 and colours>=2 and all(
                          v['interval']['mean']>0 and v['positive_sign_p']<=.05/60 for v in out.values())}
    return by_site


def finish(center,archive):
    roles = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
             'audit.log':'log','preflight.json':'reproducibility','registration.json':'reproducibility','source-verification.json':'reproducibility',
             'centre-search.json':'reproducibility','freeze.json':'reproducibility','frozen-coordinates.json':'reproducibility',Path(__file__).name:'script'}
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in roles.items()]})
    status = 'failed' if 'failure' in read(OUT/'conclusion.json') else 'completed'
    receipt = archive.submit(RUN,manifest,status,'三位置原值复用；先以同一原生答词配对，再比较答对与错色及匹配对照。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('Private archive did not verify')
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
    checked_dir(OUT,256*2**20,operation='同答色词正确和错误原场复用')
    terms = [('method',METHOD),('q','同答同色'),('q','同答异真值'),('q','读出敏感度'),('q','同错'),('q','为同一个颜色'),('q','错色')]
    history = []
    for k,s in terms:
        report = archive.request('/runs?'+urlencode({k:s,'limit':200}))
        if len(report['items'])!=report['total']:
            raise ValueError('Archive search incomplete')
        history.append({'key':k,'term':s,'matches':[(r['id'],r['plan']['analysis']['method_version']) for r in report['items']]})
    if history[0]['matches']:
        raise ValueError('Already registered')
    paths,verified_inputs = panels(archive)
    verified_inputs['codebook'] = verified(archive,PARENT,('frozen-coordinates.json','protocol.json'))
    old = read(CURRENT/'protocol.json')
    plan = old|{'title':'无档案同一色词 · 正确和明确错色的三个真实位置比较',
                'criteria':'同一最终原生色词和 EOS 的配对仅用于已观测发现；冻结坐标、原始行为门和分词位置不改。'}
    plan['analysis'] = old['analysis']|{'method_version':METHOD,'code_sha256':file_sha(Path(__file__)),'scoring_sha256':digest(FROZEN),
                                      'selection':{'sources':verified_inputs,'rules':FROZEN,'model_forward':False}}
    validate_plan(plan)
    OUT.mkdir(parents=True,exist_ok=True)
    for p in (Path(__file__),PARENT/'frozen-coordinates.json',CURRENT/'questions.jsonl'):
        shutil.copyfile(p,OUT/p.name)
    save(OUT/'protocol.json',plan)
    save(OUT/'freeze.json',FROZEN)
    save(OUT/'centre-search.json',history)
    save(OUT/'source-verification.json',verified_inputs)
    preflight = archive.preflight(plan)
    if any('same_analysis_key' in r['reasons'] for r in preflight['matches']) or not any(
            r['run_id']==verified_inputs['current']['run_id'] and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
        raise ValueError('Duplicate analysis or lost acquisition lineage')
    save(OUT/'preflight.json',preflight)
    registered = archive.start(preflight,RUN,'analysis_only','复用三个位置的原生状态与同一词表；评估静态词形和类别能否解释差异。',verified_inputs['current']['run_id'])
    save(OUT/'registration.json',registered)
    if registered['plan_sha']!=digest(plan):
        raise ValueError('Registration does not match the frozen plan')
    try:
        panels_rows,missing = candidate_rows(paths)
        pairings = {}
        for panel,rows in panels_rows.items():
            for frame in (0,1):
                frame_rows = [r for r in rows if r['frame']==frame]
                for name,tight,punct in (('exact_bare',True,False),('exact_punctuation',True,True),('same_category_variable_length',False,True)):
                    pairings[panel,frame,name] = match(frame_rows,tight,punct)
        value = read(OUT/'frozen-coordinates.json')
        w,gamma,eps,stamp = weights(value['word_token_ids'])
        arrays = {k:native_data(k,p,panels_rows[k],(w,gamma,eps),value) for k,p in paths.items()}
        donors = [r for r in lines(paths['main']/'questions.jsonl') if r['stage']=='fit']
        report,pair_rows,unmatched = {},{},{}
        for panel, allrows in arrays.items():
            report[panel],pair_rows[panel],unmatched[panel] = {},{},{}
            for frame in (0,1):
                rows = [r for r in allrows.values() if r['frame']==frame]
                key = str(frame)
                report[panel][key],pair_rows[panel][key],unmatched[panel][key] = {},{},{}
                for name,tight,punct in (('exact_bare',True,False),('exact_punctuation',True,True),('same_category_variable_length',False,True)):
                    pairs,edges,used,shared_strata = pairings[panel,frame,name]
                    result = evaluate(pairs,donors,np.asarray(value['centroids']))
                    info = {'eligible_rows':sum(punct or r['form']=='bare' for r in rows),'candidate_edges':edges,
                            'strata_with_both_outcomes':shared_strata,'pairs':len(result),'numeric_pairs':sum(r['numeric_pass'] for r in result),
                            'colours':sorted({r['right']['emitted'] for r in result}),'sites':stats(result),
                            'missing_sites':sorted(set(SITES)-set(OFFSETS[panel]))}
                    report[panel][key][name] = info
                    pair_rows[panel][key][name] = result
                    unmatched[panel][key][name] = [r['case_id'] for r in rows if r['family'] not in used]
        save(OUT/'case_results.json',{'matched':pair_rows,'unmatched':unmatched,'noneligible_answers':missing})
        save(OUT/'conclusion.json',{'panels':report,'weights':stamp,'model_forwards':0,'gates_changed':False})
        (OUT/'audit.log').write_text('Verified sources, froze match selection prior to the raw lens read, retained counterexamples. GPU forwards: 0.\n',encoding='utf-8')
    except Exception as e:
        save(OUT/'conclusion.json',{'failure':str(e),'model_forwards':0})
        save(OUT/'case_results.json',{'failure':str(e)})
        (OUT/'audit.log').write_text(f'CPU audit failure: {e}\n',encoding='utf-8')
        finish(center,archive)
        raise
    finish(center,archive)


if __name__=='__main__':
    run()
