"""Apply the original attribution-position, behaviour and colour-coordinate gates."""

from collections import defaultdict

import numpy as np
from scipy.special import softmax

from colour_coordinates_reuse import (COLORS, RESULT, RULES, lens, lines, model_scores, priors, read, save, unbits, weights)
from colour_lab_site_capture_worker import SITES


SOURCE = RESULT/'unaided_colour_shape_request_v1'


def check(directory, items, fresh, value, lens_weights):
    old = {r['case_id']:r for r in lines(SOURCE/'native-answers.jsonl')}
    short_ids = {r['case_id'] for r in items if r['frame']==0}
    references = {}
    for name in read(SOURCE/'native.json')['files']:
        with np.load(SOURCE/name,allow_pickle=False) as archive:
            ids = archive['ids'].tolist()
            if short_ids.intersection(ids):
                a,b = archive['after20'],archive['after39']
                references.update({cid:(a[i],b[i]) for i,cid in enumerate(ids) if cid in short_ids})
    with np.load(directory/'native-field.npz',allow_pickle=False) as native:
        expected_ids = [r['case_id'] for r in items]
        if native['ids'].tolist()!=expected_ids or list(fresh)!=expected_ids:
            raise ValueError('Input rows, raw field and native outputs are not in the same order')
        positions = np.array([[r['sites'][k] for k in SITES] for r in items])
        ids = np.array([[r['input_ids'][p] for p in row] for r,row in zip(items,positions,strict=True)])
        if not np.array_equal(positions,native['positions']) or not np.array_equal(ids,native['token_ids']):
            raise ValueError('Stored positions or token IDs differ from frozen material')
        fields = {k:native[k] for k in ('after20','after39','embed','span_mean')}

    groups = value['word_token_ids']
    measured = {key:lens(x if key=='span_mean' else unbits(x),*lens_weights,groups) for key,x in fields.items()}
    prefix = {}
    diag = []
    for i,r in enumerate(items):
        cid = r['case_id']
        new = np.array(fresh[cid]['scores'])
        cpu = measured['after39'][i,-1]
        row = {'case_id':cid,'frame':r['frame'],'token_ids':ids[i].tolist(),
               'lens_error':float(np.max(abs(cpu-new))),'lens_top_match':bool(cpu.argmax()==new.argmax())}
        pkey = r['family_id'],r['frame']
        signature = tuple(fields[k][i,:3].tobytes() for k in ('after20','after39'))
        if pkey in prefix:
            row['shared_precue_bits_equal'] = (prefix.pop(pkey)==signature)
        else:
            prefix[pkey] = signature
        if r['frame']==0:
            original = old[cid]
            scores = np.array(original['scores'])
            row.update(old_score_error=float(np.max(abs(scores-new))),old_top_match=bool(scores.argmax()==new.argmax()),
                       old_first_equal=original['first_id']==fresh[cid]['first_id'],
                       old_raw_equal={k:bool(np.array_equal(fields[k][i,[0,1,2,4]],x))
                                      for k,x in zip(('after20','after39'),references[cid],strict=True)})
        diag.append(row)
    if prefix:
        raise ValueError('Missing partner for one or more causal prefix checks')
    save(directory/'technical-cases.json',diag)
    thresholds = RULES['numeric']
    comparisons = [(r['lens_error'],r['lens_top_match']) for r in diag]+[
        (r['old_score_error'],r['old_top_match']) for r in diag if 'old_score_error' in r]
    short = [r for r in diag if r['frame']==0]
    precue = [r['shared_precue_bits_equal'] for r in diag if 'shared_precue_bits_equal' in r]
    report = {'raw_pairs_equal':sum(precue),'raw_pairs_total':len(precue),'short_cases':len(short),
              'short_first_words_reproduced':sum(r['old_first_equal'] for r in short),
              'short_archived_raw_exact':{k:sum(r['old_raw_equal'][k] for r in short) for k in ('after20','after39')},
              'max_group_logit_error':max(e for e,_ in comparisons),'winner_agreement':float(np.mean([v for _,v in comparisons]))}
    report['passed'] = (all(precue) and all(r['old_first_equal'] for r in short)
                        and report['max_group_logit_error']<=thresholds['max_group_logit_error']
                        and report['winner_agreement']>=thresholds['min_final_top_group_agreement'])
    return report,old,measured


def behavior(rows):
    per_frame = []
    by_pair = defaultdict(lambda:defaultdict(list))
    for r in rows:
        by_pair[r['pair'],r['frame']][r['attribute']].append(r['original_logit_margin'])
    keys = sorted({k for k,_ in by_pair})
    margins = np.array([[np.mean(by_pair[k,f]['color'])-np.mean(by_pair[k,f]['shape']) for k in keys] for f in (0,1)])
    rng = np.random.default_rng(3194)
    picks = rng.integers(len(keys),size=(10000,len(keys)))
    lower = float(np.quantile(margins[:,picks].mean(2).min(0),.05))
    for f,v in enumerate(margins):
        c = [r for r in rows if r['frame']==f and r['attribute']=='color']
        s = [r for r in rows if r['frame']==f and r['attribute']=='shape']
        result = {'n':len(c),'colour_correct':sum(r['original_correct'] for r in c),
                  'colour_single_eos':sum(r['eos'] and r['word'] in COLORS for r in c),
                  'shape_noncolour_eos':sum(r['eos'] and bool(r['output'].strip()) and r['word'] not in COLORS for r in s),
                  'colour_eos':sum(r['eos'] for r in c),'shape_eos':sum(r['eos'] for r in s),
                  'margin_mean':float(v.mean()),'margin_positive':int((v>0).sum())}
        result['passed'] = bool(result['colour_correct']/len(c)>=.65 and result['colour_single_eos']/len(c)>=.85
                                and result['shape_noncolour_eos']/len(s)>=.75 and v.mean()>=.25 and (v>0).mean()>=.60)
        per_frame.append(result)
    pairs = [{'pair':k,'frame':f,'contrast':float(margins[f,i])} for f in (0,1) for i,k in enumerate(keys)]
    return {'pairs':len(keys),'frames':per_frame,'simultaneous_margin_lower':lower,
            'passed':len(keys)>=24 and lower>0 and all(r['passed'] for r in per_frame)},pairs


def score(directory, stage):
    items = lines(directory/'questions.jsonl')
    fresh = {r['case_id']:r for r in read(directory/'native-answers.json')}
    value = read(directory/'frozen-coordinates.json')
    w,gamma,eps,metadata = weights(value['word_token_ids'])
    technical,old,measured = check(directory,items,fresh,value,(w,gamma,eps))
    save(directory/'lens-identity.json',metadata)
    conclusion = {'stage':stage,'technical':technical,'behavior':None,'geometry':None}
    rows = []
    for idx,r in enumerate(items):
        cid = r['case_id']
        data = old[cid] if r['frame']==0 else fresh[cid]
        scores = data['scores']
        row = {'case_id':cid,'source_case_id':r['source_case_id'],'object':r['id'],'family':r['family_id'],
               'frame':r['frame'],'attribute':r['attribute'],'human_votes':r['reference'],'category':r['category'],
               'noun':r['noun'],'pair':r['pair'],'expected':r['expected'],'competing_colour':r['other'],
               'positions':{s:{'position':p,'token_id':r['input_ids'][p]} for s,p in r['sites'].items()},
               'field_file':'native-field.npz','field_row':idx,'first_id':fresh[cid]['first_id'],
               'output':data['output'],'eos':data['eos'] if data['output'] is not None else None,'word':data['word'],
               'generated_ids':data['generated_ids'],'original_correct':data['correct'] if r['attribute']=='color' else None,
               'answer_source':'archived_short_same_prompt' if r['frame']==0 else ('new_long' if stage=='observation' else 'not_generated'),
               'original_logit_margin':scores[COLORS.index(r['expected'])]-scores[COLORS.index(r['other'])],
               'partition':r['partitions']['prior_family']}
        rows.append(row)
    if stage=='observation' and technical['passed']:
        conclusion['behavior'],pairs = behavior(rows)
        save(directory/'pair-results.json',pairs)
        if conclusion['behavior']['passed']:
            source = RESULT/'unaided_name_colour_memory_v1'/'questions.jsonl'
            fit = [dict(family=q['family_id'],object=q['id'],category=q['category'],noun=q['noun'],human_votes=q['reference'],frame=q['frame'])
                   for q in lines(source) if q['stage']=='fit']
            offsets = np.log([len(g) for g in value['word_token_ids']])
            geometry = {}
            for f in (0,1):
                selected = [r for r in rows if r['partition']=='eval' and r['frame']==f and r['attribute']=='color']
                donors = [r for r in fit if r['frame']==1-f]
                if {r['family'] for r in selected}&{r['family'] for r in donors}:
                    raise ValueError('Frozen fit and evaluation family sets intersect')
                for r in selected:
                    i = r['field_row']
                    r['predictions'] = {f'B{b}/{s}':softmax((measured[f'after{b}'][i,SITES.index(s)]-offsets)/2).tolist()
                                        for b in (20,39) for s in ('noun','cue','answer')}
                    r['predictions'].update({k:softmax((measured[m][i]-offsets)/2).tolist() for k,m in
                            [('static_last','embed'),('static_average','span_mean')]})
                    r['predictions'].update(priors(r,donors))
                geometry[f] = {'families':len({r['family'] for r in selected}),'colours':len({r['expected'] for r in selected}),
                               'reads':model_scores(selected,value)}
            conclusion['geometry'] = geometry
    save(directory/'case_results.json',rows)
    save(directory/'conclusion.json',conclusion)
    return conclusion
