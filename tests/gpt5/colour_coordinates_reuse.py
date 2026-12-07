"""Test a frozen external Lab codebook and native colour-word lens on archived prompts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.special import logsumexp, softmax

from c022_b28_b38_preflight import check_sealed
from c022_bounded_bf16_reader import bf16_range, range_chunks
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from run_c022_genus_frame_transfer import readback
from shared.dist_protocol.mechanism_trace import unbits
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center


RESULT = ROOT / 'tests/gpt5/result'
OUT = RESULT / 'colour_coordinates_reuse_v1'
METHOD = 'coda-external-chip-lab-fixed-unembedding-transfer.v1'
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
MODEL = ROOT / 'models/hf/Qwen3-14B'
SNAP = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
SNAPSHOT_PROOF = RESULT / 'c022_goodfire_paired_frame_rank_audit_v1/prospective/execution/verified-model-snapshot.json'
SOURCES = {'chip_fit': 'chip_spectrum_naming_v1', 'chip_eval': 'chip_spectrum_naming_v1/d50-complement',
           'main': 'unaided_name_colour_memory_v1', 'shape': 'unaided_colour_shape_request_v1',
           'cue': 'routine-work/run-t4y61hp3', 'flower': 'routine-work/run-2sm4bccw'}
FIELDS = {'B20': 'after20', 'B39': 'after39'}
SITES = {'main': {'noun': 1, 'answer': 3}, 'shape': {'noun': 1, 'answer': 3},
         'cue': {'noun': 0, 'cue': 1, 'after_cue': 2, 'answer': 3}, 'flower': {'noun': 0, 'answer': 2}}
RULES = {
    'coordinate': 'vote-fraction-weighted CIELAB centroids for 11 predefined basic terms from 71 main chips only; grey=gray, purple / violet=purple; at least 6 votes and 4 chips per term, no model data; verify via 76 complement chips',
    'candidate_layers': ['B20', 'B39'], 'positions': SITES, 'no_oracle_position_fill': True,
    'readout': 'original fixed output row weights and final RMSNorm applied to raw residual, BF16 norm and scores, calibrated on archived final group logits; group log-mean-exp and softmax temperature 2 then Lab expectation; no object feature fit',
    'controls': ['fit families global, WordNet category, 5 char-trigram neighbors; static last and average noun embeddings through identical readout',
                 'same lens categorical winner and geometry-label shuffle preserving reference and scores',
                 'identical name causal prefix, post-cue shape arm, same species alternative name, same genus different species and observed vs not observed group'],
    'accuracy': 'human typical distribution and mean Lab reference separately from original free answer; all old exposed, family held out only from fitted controls; model weights untouched',
    'numeric': {'min_final_top_group_agreement': .99, 'max_group_logit_error': .30, 'require_precue_shape_prefix_equal': True},
    'external_gate': {'min_distinct_fit_chips_per_word': 4, 'min_fit_votes_per_word': 6,
                      'min_distinct_reference_hues': 12, 'min_brier_gain': .05, 'sigma_lab': 20.0},
    'main_gate': {'min_families_each_frame': 32, 'min_colours': 4, 'min_gain_delta_E76': 3.0,
                  'min_free_complete_accuracy': .65, 'min_free_single_basic': .85, 'simultaneous_one_sided': .95},
    'control_gate': {'same_object_alias_min_disjoint_families': 12, 'same_genus_different_colour_min_disjoint_families': 24,
                     'shape_requires_original_two_frame_behavior_gate': True, 'minimum_mean_gain_delta_E76': 3.0},
    'bootstrap': {'seed': 3603, 'draws': 10000, 'main_comparisons_per_frame': 20},
    'geometric_shuffle': '999 fixed permutations of the association between predicted colour groups and Lab prototype positions, keeping reference geometry unchanged; diagnostic family mean distance',
    'no_intervention_or_new_forward': True,
}
ROLES = {'questions.jsonl': 'questions', 'case_results.json': 'case_results', 'conclusion.json': 'results',
         'protocol.json': 'protocol', 'freeze.json': 'reproducibility', 'frozen-coordinates.json': 'reproducibility',
         'source-verification.json': 'reproducibility', 'center-query.json': 'reproducibility',
         'preflight.json': 'reproducibility', 'registration.json': 'reproducibility', 'controls-and-counterexamples.json': 'evidence',
         'scoring.log': 'log', 'status.json': 'reproducibility', Path(__file__).name: 'script'}


def lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def log(message):
    print(message, flush=True)
    with (OUT / 'scoring.log').open('a', encoding='utf-8') as stream:
        print(message, file=stream, flush=True)


def search(archive):
    terms = [('method', METHOD)] + [('q', q) for q in ('颜色几何', '色卡', '颜色坐标', '色相', '无档案',
                                                      '颜色与形状', '同属异色', '明示颜色', '读完物名')]
    results = []
    for key, term in terms:
        complete = {}
        for offset in range(0, 5000, 200):
            page = archive.request('/runs?' + urlencode({key: term, 'limit': 200, 'offset': offset}))
            for row in page['items']:
                complete[row['id']] = row['plan']['title']
            if len(complete) >= page['total'] or not page['items']:
                break
        if len(complete) != page['total']:
            raise ValueError('incomplete center search query')
        results.append({'field': key, 'query': term, 'total': len(complete), 'matches': complete})
    save(OUT / 'center-query.json', results)
    if results[0]['total']:
        raise ValueError('same method appears in the formal archive')


def verify_sources(archive):
    files = {'chip_fit': ['source-consensus/case_results.jsonl'], 'chip_eval': ['case_results.jsonl', 'geometry.json'],
             'flower': ['questions.jsonl', 'case_results.jsonl', 'protocol.json', 'discovery-positions.npz']}
    for key in ('main', 'shape', 'cue'):
        folder = RESULT / SOURCES[key]
        native = read(folder / 'native.json')
        if native['weights'] != SNAP or not native['exact']:
            raise ValueError(f'{key} native archive has incomplete identity')
        files[key] = ['native.json','questions.jsonl','case_results.jsonl','protocol.json','native-answers.jsonl','conclusion.json',*native['files']]
    sources = {}
    for key, names in files.items():
        folder = RESULT / SOURCES[key]
        local = read(folder / 'server-receipt.json')
        run = local['run_id']
        receipt = archive.request('/runs/'+run+'/receipt?verify=true')
        if not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified' or receipt['receipt_sha256'] != local['receipt_sha256']:
            raise ValueError(f'receipt does not verify: {key}')
        hashes = {a['name']:a['sha256'] for a in receipt['artifacts'] if a['availability'] == 'uploaded'}
        actual = {name: file_sha(folder / name) for name in names}
        if any(hashes.get(name) != value for name, value in actual.items()):
            raise ValueError(f'receipt-bound artifact differs: {key}')
        if 'protocol.json' in names and read(folder/'protocol.json')['acquisition']['model_snapshot'] != SNAP:
            raise ValueError(f'wrong model for {key}')
        sources[key] = {'run': run, 'receipt_sha256': receipt['receipt_sha256'], 'artifacts': actual}
        log(f'Verified {key}, {len(names)} parent files')
    save(OUT / 'source-verification.json', sources)
    return sources


def chips(key):
    folder = RESULT / SOURCES[key]
    source = folder / ('source-consensus/case_results.jsonl' if key=='chip_fit' else 'case_results.jsonl')
    all_lab = read(RESULT / SOURCES['chip_eval'] / 'geometry.json')['all_lab']
    table = {}
    for row in lines(source):
        previous = table.setdefault(row['chip'], {'lab': all_lab[row['chip']], 'hue': row['hue'],
                                                 'counts': np.zeros(len(COLORS)), 'total': 0})
        if previous['hue'] != row['hue'] or previous['lab'] != row.get('lab', previous['lab']):
            raise ValueError('non-identical physical coordinates across archived observer groups')
        for color, n in row['observed'].items():
            canon = {'grey':'gray','purple / violet':'purple'}.get(color, color)
            if canon in COLORS:
                previous['counts'][COLORS.index(canon)] += n
            previous['total'] += n
    return table


def freeze_coordinates():
    fit = chips('chip_fit')
    xyz = np.array([r['lab'] for r in fit.values()])
    n = np.array([r['counts'] for r in fit.values()])
    ratios = n/np.array([r['total'] for r in fit.values()])[:, None]
    if (len(fit) != 71 or (n.sum(axis=0)<6).any() or ((n>0).sum(axis=0)<4).any()):
        raise ValueError('too few archived chips per frozen basic colour')
    coordinates = (ratios.T@xyz)/ratios.sum(axis=0)[:, None]
    plan = read(RESULT / SOURCES['main'] / 'protocol.json')
    vocab = plan['analysis']['selection']['choices']
    if len(vocab) != len(COLORS) or len({v for row in vocab for v in row}) != sum(map(len,vocab)):
        raise ValueError('colour-word groups are incomplete or overlapping')
    value = {'fit_chips': sorted(fit), 'colors': COLORS, 'centroids': coordinates.tolist(), 'word_token_ids': vocab,
             'per_color_chip_counts': dict(zip(COLORS, (n>0).sum(axis=0).tolist(), strict=True)),
             'per_color_vote_counts': dict(zip(COLORS, n.sum(axis=0).astype(int).tolist(), strict=True)),
             'prior': (n.sum(axis=0)/n.sum()).tolist()}
    save(OUT / 'frozen-coordinates.json', value)
    return value


def weights(choice):
    index_file = MODEL / 'model.safetensors.index.json'
    index = read(index_file)['weight_map']
    manifest = read(SNAPSHOT_PROOF)
    used = ('lm_head.weight', 'model.norm.weight')
    linked = sorted({index[key] for key in used} | {'config.json','tokenizer.json'})
    if manifest['sha256'] != SNAP or any(file_sha(MODEL/file)!=manifest['files'][file]['sha256'] for file in linked):
        raise ValueError('live model rows or tokenizer differ from the verified snapshot')
    vocab = [i for group in choice for i in group]
    shape, offset = bf16_range(MODEL/index[used[0]], used[0])
    width = shape[1]
    if width != 5120 or any(i<0 or i>=shape[0] for i in vocab):
        raise ValueError('unexpected frozen unembedding dimensions')

    def section(name, offset, size):
        data = b''.join(range_chunks(MODEL/index[name], offset, size*2))
        return unbits(np.frombuffer(data,dtype='<u2'))

    rows = np.stack([section(used[0], offset+2*width*i, width) for i in vocab])
    norm_shape, norm_offset = bf16_range(MODEL/index[used[1]], used[1])
    if norm_shape != (width,):
        raise ValueError('unexpected model normalization dimensions')
    gamma = section(used[1], norm_offset, width)
    metadata = {'model_snapshot': SNAP, 'index_sha256': file_sha(index_file), 'file_hashes': {f:manifest['files'][f]['sha256'] for f in linked},
                'lens_parameter_sha256': digest([rows.tolist(), gamma.tolist()])}
    return rows, gamma, float(read(MODEL/'config.json')['rms_norm_eps']), metadata


def bfround(x):
    raw = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((raw + np.uint32(0x7fff) + ((raw>>16)&1))&np.uint32(0xffff0000)).view(np.float32)


def lens(x, weight, gamma, eps, vocab):
    # Qwen3 casts the RMS-normalized input to BF16 before multiplying gamma.
    normalized = bfround(bfround(x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*gamma)
    logits = bfround(normalized@weight.T)
    splits = np.cumsum(list(map(len,vocab)))[:-1]
    return np.stack([logsumexp(v.astype(np.float64),axis=-1) for v in np.split(logits,splits,axis=-1)],axis=-1)


def read_panel(key, weights_here, value):
    folder = RESULT / SOURCES[key]
    if key=='flower':
        with (folder/'questions.jsonl').open(encoding='utf-8') as stream:
            # Only material declared as executed discovery enters the parser.
            qs = {q['case_id']: q for line in stream if '"stage":"discovery"' in line or '"stage": "discovery"' in line
                  for q in [json.loads(line)]}
    else:
        qs = {q['case_id']: q for q in lines(folder/'questions.jsonl')}
    outcomes_file = 'case_results.jsonl' if key=='flower' else 'native-answers.jsonl'
    old = {row['case_id']: row for row in lines(folder/outcomes_file) if row.get('output') is not None}
    bins = ['discovery-positions.npz'] if key=='flower' else list(read(folder/'native.json')['files'])
    positions = SITES[key]
    vocab = value['word_token_ids']
    word_offsets = np.log(np.array(list(map(len,vocab))))
    outputs, check, observed_cases = {}, [], set()
    native_pair = {}
    for name in bins:
        with np.load(folder/name, allow_pickle=False) as block:
            ids = block['ids'].tolist()
            observed_cases.update(ids)
            data = {'B20':block['hs'][:,21], 'B39':block['hs'][:,40], 'embed':block['hs'][:,0]} if key=='flower' else (
                {layer:block[field] for layer,field in FIELDS.items()}|{'embed':block['embed']})
            named = {layer: lens(unbits(arr), *weights_here, vocab) for layer, arr in data.items()}
            mean = None if key=='flower' else lens(block['span_mean'],*weights_here,vocab)
            for j, cid in enumerate(ids):
                q = qs[cid]
                sites = q.get('sites',q.get('landmarks'))
                sequence = q['input_ids']
                if (sites[positions['answer']] != len(sequence)-1 or sites[positions['noun']] != q.get('span', q.get('entity_tokens'))[-1]):
                    raise ValueError('native readout does not align to frozen token boundary')
                if key=='flower' and (sites != block['positions'][j].tolist() or [sequence[i] for i in sites]!=block['token_ids'][j].tolist()):
                    raise ValueError('plant archive position disagrees with original prompt')
                if key in ('cue','shape'):
                    pair = q['changed_position'] if key=='shape' else sites[1]
                    if not sites[positions['noun']] < pair < sites[positions['answer']]:
                        raise ValueError('incorrect causal timing on pair')
                    token = (q['id'],q['frame'])
                    raw_prefix = [data[layer][j,positions['noun']].tobytes() for layer in FIELDS]
                    signature = (sequence[:pair],raw_prefix)
                    if token in native_pair and native_pair[token] != signature:
                        raise ValueError('identical causal prefix has different native bits')
                    native_pair[token] = signature
                native = old[cid]
                archived = np.array(native.get('scores',native.get('color_scores',[])))
                actual = named['B39'][j,positions['answer']]
                if archived.shape != (len(COLORS),):
                    raise ValueError('archived final colour scores are incomplete')
                check.append({'id':cid,'max_abs_group_logit_error':float(np.max(abs(archived-actual))),
                              'same_colour_group_top':bool(archived.argmax()==actual.argmax())})
                estimates = {f'{layer}/{site}': softmax((named[layer][j,idx]-word_offsets)/2).tolist()
                             for layer in FIELDS for site,idx in positions.items()}
                estimates['static_last'] = softmax((named['embed'][j,positions['noun']]-word_offsets)/2).tolist()
                if mean is not None:
                    estimates['static_average'] = softmax((mean[j]-word_offsets)/2).tolist()
                reference = q.get('reference')
                if reference is None:
                    reference = np.eye(len(COLORS))[COLORS.index(q['expected'])].tolist()
                elif len(reference)!=len(COLORS) or COLORS[int(np.argmax(reference))]!=q['expected']:
                    raise ValueError('human reference order does not match archive target')
                outputs[cid] = {'case_id':cid,'family':q['family_id'],'object':q.get('id',q.get('taxon')),'noun':q['noun'],
                    'panel': key, 'stage':q['stage'],'frame':q['frame'],'category':q.get('category',q.get('family')),
                    'attribute':q.get('attribute','color'),'expected':q['expected'],'human_votes': reference,
                    'output':native['output'],'eos':native['eos'],'original_correct':native.get('correct',False),
                    'word':native.get('word'),'predictions':estimates,'file':name,'row':j,
                    'positions': {site: {'position':sites[idx],'token_id':sequence[sites[idx]]} for site,idx in positions.items()},
                    'missing_cue': 'archived split has no native readout after colour/shape request before the final prompt token' if 'cue' not in positions else None,
                    'form':q.get('form'),'genus':q.get('genus'),'peer':q.get('peer'),'pair':q.get('pair'),
                    'physical_references':q.get('refs')}
    return outputs, check, sorted(set(qs)-observed_cases)


def euclidean(a,b):
    return float(np.linalg.norm(a-b))


def distrow(p, truth, axes):
    return euclidean(np.asarray(p)@axes, truth@axes)


def interval(scores, alpha=.05):
    scores = np.asarray(scores, float)
    if not len(scores):
        return {'n':0,'mean':None,'lower':None,'upper':None}
    rng = np.random.default_rng(RULES['bootstrap']['seed'])
    draws = rng.integers(0,len(scores),size=(RULES['bootstrap']['draws'],len(scores)))
    lo,hi = np.quantile(scores[draws].mean(axis=1),[alpha,1-alpha])
    return {'n':len(scores),'mean':float(scores.mean()),'lower':float(lo),'upper':float(hi)}


def family_metric(rows, value, alpha=.05):
    groups = defaultdict(list)
    for r in rows:
        groups[r['family']].append(value(r))
    return interval([np.mean(groups[k]) for k in sorted(groups)],alpha)


def chip_test(value):
    test = chips('chip_eval')
    if len(test)!=76 or set(test).intersection(value['fit_chips']):
        raise ValueError('external physical reference shares a fit chip')
    axes, prior = map(np.asarray,(value['centroids'],value['prior']))
    result = []
    for chip,row in test.items():
        if not row['counts'].sum():
            continue
        actual = row['counts']/row['counts'].sum()
        prediction = softmax(-np.sum((axes-row['lab'])**2,axis=1)/(2*20**2))
        loss = lambda p: 1 + p@p - 2*p@actual
        result.append({'chip':chip,'family':row['hue'],'lab':row['lab'],'known_votes':int(row['counts'].sum()),
                       'all_votes':row['total'],'loss':float(loss(prediction)),'prior_loss':float(loss(prior)),
                       'expected_hit':float(actual[prediction.argmax()]),'votes':row['counts'].astype(int).tolist()})
    gain = family_metric(result,lambda r:r['prior_loss']-r['loss'])
    return {'n_chips':len(result),'gain':gain,'passed':gain['n']>=12 and gain['mean']>=.05 and gain['lower']>0},result


def normal_votes(row):
    ref = np.asarray(row['human_votes'],float)
    return ref/ref.sum()


def trigrams(word):
    word = '^'+word.casefold()+'$'
    return {word[i:i+3] for i in range(len(word)-2)}


def priors(row, earlier):
    donors = [r for r in earlier if r['family']!=row['family']]
    y = {r['object']:normal_votes(r) for r in donors}
    global_mean = np.mean(list(y.values()),axis=0)
    matched = [y[r['object']] for r in donors if r['category']==row['category']]
    t = trigrams(row['noun'])
    neighbors = sorted(donors,key=lambda r:(-len(t&trigrams(r['noun']))/max(1,len(t|trigrams(r['noun']))),r['noun']))[:5]
    return {'global_prior':global_mean.tolist(),'category_prior':(np.mean(matched,axis=0) if matched else global_mean).tolist(),
            'spelling_prior':np.mean([y[r['object']] for r in neighbors],axis=0).tolist()}


def model_scores(rows, value, grade=True):
    axes = np.array(value['centroids'])
    grades = {}
    for r in rows:
        r['lab_distance'] = {name:distrow(p,normal_votes(r),axes) for name,p in r['predictions'].items()}
        r['coordinate_lab'] = {name:(np.array(p)@axes).tolist() for name,p in r['predictions'].items() if '/' in name}
    if not grade:
        return grades
    candidates = [name for name in rows[0]['predictions'] if '/' in name]
    rng = np.random.default_rng(3603)
    permutations = np.stack([rng.permutation(len(COLORS)) for _ in range(999)])
    counts = Counter(r['family'] for r in rows)
    family_weights = np.array([1/(counts[r['family']]*len(counts)) for r in rows])
    targets = np.stack([normal_votes(r)@axes for r in rows])
    for candidate in candidates:
        base = ['global_prior','category_prior','spelling_prior','static_last','static_average']
        gains = {name:family_metric(rows,lambda r:r['lab_distance'][name]-r['lab_distance'][candidate],.05/20) for name in base}
        direct = family_metric(rows,lambda r:distrow(np.eye(len(COLORS))[np.argmax(r['predictions'][candidate])],normal_votes(r),axes)
                                -r['lab_distance'][candidate])
        masses = np.array([r['predictions'][candidate] for r in rows])
        null = np.linalg.norm(masses@axes[permutations]-targets[None],axis=-1)@family_weights
        actual = float(np.linalg.norm(masses@axes-targets,axis=1)@family_weights)
        grades[candidate] = {'distance':family_metric(rows,lambda r:r['lab_distance'][candidate]),'gains':gains,
           'geometry_shuffle':{'null_mean':float(null.mean()),'p':float((1+(null<=actual).sum())/(len(null)+1))},
           'categorical_top1_vs_lab_barycentre':direct,'predicts_human_mode':sum(COLORS[int(np.argmax(r['predictions'][candidate]))]==r['expected'] for r in rows),
           'passes_all_baselines':all(v['n']>=32 and v['mean']>=3 and v['lower']>0 for v in gains.values())}
    return grades


def main_frame(rows, value):
    scores = {}
    for frame in (0,1):
        train = [r for r in rows.values() if r['stage']=='fit' and r['frame']==1-frame]
        test = [r for r in rows.values() if r['stage']=='eval' and r['frame']==frame]
        if not {r['family'] for r in train}.isdisjoint(r['family'] for r in test):
            raise ValueError('old family partition overlaps')
        for r in test:
            r['predictions'].update(priors(r, train))
        report = model_scores(test, value)
        accuracy = float(np.mean([r['original_correct'] for r in test]))
        single = float(np.mean([r['eos'] and r['word'] in COLORS for r in test]))
        scores[frame] = {'rows':len(test),'families':len({r['family'] for r in test}), 'colours':len({r['expected'] for r in test}),
            'free_accuracy':accuracy,'single_colour':single,'behaviour_passed':accuracy>=.65 and single>=.85,'reads':report}
    return scores


def paired_shape(rows, value):
    model_scores(list(rows.values()),value,False)
    report = {}
    pairs = {(r['object'], r['frame']):{} for r in rows.values()}
    for row in rows.values():
        pairs[row['object'],row['frame']][row['attribute']] = row
    for frame in (0,1):
        paired = [{'family':v['color']['family'],'pair':v} for (i,f),v in pairs.items() if f==frame]
        if any(set(r['pair'])!={'color','shape'} for r in paired):
            raise ValueError('shape control is incomplete')
        def delta(row,key):
            return row['pair']['shape']['lab_distance'][key]-row['pair']['color']['lab_distance'][key]
        result = {key:family_metric(paired,lambda r:delta(r,key)) for key in paired[0]['pair']['color']['lab_distance'] if '/' in key}
        names = [r['pair']['color'] for r in paired]
        report[frame] = {'n_pairs':len(paired),'free_accuracy':float(np.mean([r['original_correct'] for r in names])),
                        'colour_completed':sum(r['eos'] for r in names), 'shape_completed':sum(r['pair']['shape']['eos'] for r in paired),
                        'shape_noncolour':sum(r['pair']['shape']['eos'] and r['pair']['shape']['word'] not in COLORS for r in paired),
                        'distance_by_arm':{arm:{key:family_metric(paired,lambda r:r['pair'][arm]['lab_distance'][key])
                                                 for key in result} for arm in ('color','shape')},
                        'colour_minus_shape_distance_gain':result}
    return report


def flower_controls(rows, value):
    axes = np.array(value['centroids'])
    model_scores(list(rows.values()),value,False)
    alias, siblings = [], []
    master = {(r['object'],r['frame']):r for r in rows.values() if r['form']=='primary'}
    if not master:
        nonalias = {r['form'] for r in rows.values() if r['form']!='alias'}
        if len(nonalias)!=1:
            raise ValueError('ambiguous native flower name forms')
        master = {(r['object'],r['frame']):r for r in rows.values() if r['form']!='alias'}
    groups = defaultdict(list)
    for r in master.values():
        groups[r['genus'],r['frame']].append(r)
    for other in rows.values():
        if other['form']!='alias':
            continue
        first = master[other['object'],other['frame']]
        if first['physical_references'] != other['physical_references'] or first['expected']!=other['expected']:
            raise ValueError('alias does not identify the same archived organism')
        alias.append({'family':first['family'],'frame':first['frame'],'cases':[first['case_id'],other['case_id']],
                      'outputs':[first['output'],other['output']],'expected':first['expected'],
                      'same_species_distance':{k:euclidean(np.array(first['coordinate_lab'][k]),np.array(other['coordinate_lab'][k]))
                                               for k in first['coordinate_lab']}})
    for group in groups.values():
        for i, a in enumerate(group):
            for b in group[i+1:]:
                if a['expected']==b['expected']:
                    continue
                delta = {key: (distrow(a['predictions'][key],normal_votes(b),axes)-a['lab_distance'][key]
                          + distrow(b['predictions'][key],normal_votes(a),axes)-b['lab_distance'][key])/2 for key in a['coordinate_lab']}
                siblings.append({'family':a['family'],'genus':a['genus'],'frame':a['frame'],'cases':[a['case_id'],b['case_id']],
                                 'expected':[a['expected'],b['expected']],'outputs':[a['output'],b['output']],
                                 'both_original_correct':a['original_correct'] and b['original_correct'], 'own_vs_sibling_lab_gain':delta})
    return {'alias_rows':len(alias), 'alias_families':len({r['family'] for r in alias}),
            'sibling_pairs':len(siblings),'sibling_families':len({r['family'] for r in siblings}),
            'sibling_gains':{k:family_metric(siblings,lambda r:r['own_vs_sibling_lab_gain'][k]) for k in siblings[0]['own_vs_sibling_lab_gain']}},alias,siblings


def object_category_pairs(rows,value):
    axes = np.array(value['centroids'])
    groups = defaultdict(list)
    for r in rows.values():
        if r['attribute']=='color':
            groups[r['frame'],r['pair']].append(r)
    out = []
    for (frame,pair), members in sorted(groups.items()):
        if len(members)!=2:
            raise ValueError('stored CoDa same-category pair is incomplete')
        a,b = members
        if a['expected']==b['expected']:
            continue
        delta = {key:(distrow(a['predictions'][key],normal_votes(b),axes)-a['lab_distance'][key]
                     +distrow(b['predictions'][key],normal_votes(a),axes)-b['lab_distance'][key])/2 for key in a['coordinate_lab']}
        out.append({'frame':frame,'pair':pair,'family':pair,'category':a['category'],'cases':[a['case_id'],b['case_id']],
                    'expected':[a['expected'],b['expected']],'outputs':[a['output'],b['output']], 'own_vs_other_lab_gain':delta})
    return {frame:{'n_pairs':sum(r['frame']==frame for r in out),
               'gains':{key:family_metric([r for r in out if r['frame']==frame],lambda r:r['own_vs_other_lab_gain'][key])
                        for key in out[0]['own_vs_other_lab_gain']}} for frame in (0,1)},out


def begin(archive,sources,value,model_identity):
    parent = archive.request('/runs/'+sources['main']['run'])['plan']
    shutil.copyfile(RESULT/SOURCES['main']/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__), OUT/Path(__file__).name)
    freeze = {'rules':RULES,'code_sha256':file_sha(Path(__file__)),'coordinates_sha256':file_sha(OUT/'frozen-coordinates.json'),
              'parent_sources':sources, 'parameter_identity':model_identity,'calibration_only_color_chips':len(value['fit_chips']),
              'exposure':'already seen model prompts, not used to fit colour coordinates or model lens; previous fit/eval family split remains protected from new fitting'}
    save(OUT/'freeze.json',freeze)
    plan = parent | {'title':'色卡颜色坐标与固定色词读出能否跨无档案新家族复用',
        'objective':'检验只给物名时固定颜色坐标能否在物名、属性词和答前读出，保留同物异名和同类异色反例',
        'principle':'以实测色卡和匿名人群词票冻结 Lab 坐标，使用原模型同一色词输出行读已有原场；不以目标物家族拟合坐标或读出',
        'hypothesis':'若导航所需颜色关系可复用，将在未拟合家族上保留典型色位置且胜过颜色先验及静态词形',
        'alternatives':'色词输出空间、种类先验、问法及词形足以解释差异；三个同题读出位和强身份对照不足',
        'criteria':'冻结分色卡外部、原值核验、两问法整族及三位置、对照与行为门。缺测标明，失败不启动干预。',
        'dataset':parent['dataset']|{'revision':'chip-centroids-fixed-lens-v1','exposure':freeze['exposure']},
        'analysis':{'method_version':METHOD,'code_sha256':freeze['code_sha256'],'scoring_sha256':digest(RULES),
                    'selection':{'freeze':file_sha(OUT/'freeze.json'),'candidate_layers':list(FIELDS),'source_run_ids':[s['run'] for s in sources.values()]},
                    'required_artifact_roles':sorted(set(ROLES.values()))}}
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    check = archive.preflight(plan)
    save(OUT/'preflight.json',check)
    if any('same_analysis_key' in r['reasons'] for r in check['matches']) or not any(
                 r['run_id']==sources['main']['run'] and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('dedup did not identify the original acquisition, or same analysis already exists')
    registration = archive.start(check,'colour-lab-reuse-'+digest(plan)[:18],'analysis_only',
                '冻结独立色卡参照后，对既有无档案原场做 B20/B39 三位置与身份对照，新增 GPU 前向 0。',sources['main']['run'])
    if registration['plan_sha']!=digest(plan):
        raise ValueError('registration does not bind to frozen analysis')
    save(OUT/'registration.json',registration)
    log(f"Registered {registration['id']} before reading model outcomes")


def analyse(weight_values, value):
    external, chip_rows = chip_test(value)
    panels, technical, raw_absent = {}, {}, {}
    for key in ('main','shape','cue','flower'):
        rows, checks, absent = read_panel(key,weight_values,value)
        panels[key] = rows
        technical[key] = {'cases':len(checks),'max_error':max(v['max_abs_group_logit_error'] for v in checks),
                          'top_agreement':sum(v['same_colour_group_top'] for v in checks)/len(checks)}
        raw_absent[key] = absent
        log(f'{key} native fields and archived final group logits compared for {len(checks)} prompts')
    if any(a['max_error']>.30 or a['top_agreement']<.99 for a in technical.values()):
        save(OUT/'case_results.json', {'native_checks':technical, 'no_forward':True})
        raise ValueError(f'frozen final numerical readback gate failed: {technical}')
    main = main_frame(panels['main'],value)
    shape = paired_shape(panels['shape'],value)
    cue = paired_shape(panels['cue'],value)
    coda_pairs, coda_examples = object_category_pairs(panels['shape'],value)
    flower, alias, sibling = flower_controls(panels['flower'],value)
    represented = {'B20_noun':all(main[f]['reads']['B20/noun']['passes_all_baselines'] for f in (0,1)),
                   'B39_noun':all(main[f]['reads']['B39/noun']['passes_all_baselines'] for f in (0,1)),
                   'B20_answer':all(main[f]['reads']['B20/answer']['passes_all_baselines'] for f in (0,1)),
                   'B39_answer':all(main[f]['reads']['B39/answer']['passes_all_baselines'] for f in (0,1))}
    failures = ['only 20 archived families with actual request-token native values, below 32; main and strict alias/sibling panels lack this boundary']
    if not external['passed']:
        failures.append('external fixed Lab codebook did not clear its physical reference gate')
    if not all(main[f]['behaviour_passed'] and main[f]['colours']>=4 for f in (0,1)):
        failures.append('original free behavior or reference coverage gate failed')
    if not any(represented[key] for key in ('B20_noun','B39_noun')):
        failures.append('noun-end fixed codebook did not beat all frozen controls on both frames')
    if not read(RESULT/SOURCES['shape']/'conclusion.json')['behavior_pass']:
        failures.append('original shape two-frame complete behavior gate failed')
    if flower['alias_families']<12 or flower['sibling_families']<24:
        failures.append('alias or independent same-genus different-colour controls below frozen coverage')
    main_eval = [r for r in panels['main'].values() if r['stage']=='eval']
    worst = sorted(main_eval,key=lambda r:r['lab_distance']['B39/answer']-r['lab_distance']['category_prior'],reverse=True)[:12]
    save(OUT/'case_results.json', {'panels':{key:list(rows.values()) for key,rows in panels.items()}, 'missing_case_ids':raw_absent})
    save(OUT/'controls-and-counterexamples.json', {'chip_held':chip_rows,'alias_cases':alias,'sibling_cases':sibling,
        'coda_same_class_different_typical_colour':coda_examples,'main_largest_errors_vs_category':worst})
    save(OUT/'conclusion.json', {'external':external,'numeric':technical,'main':main,'shape':shape,'cue_diagnostic':cue,
        'plant_controls':flower,'coda_category_controls':coda_pairs,'main_readout_pass':represented,
        'missing_native':{k:len(v) for k,v in raw_absent.items()},
        'full_gate_passed':not failures,'failures':failures,'intrinsic_geometry_established':False,'new_model_forwards':0})


def finish(center, archive):
    status = read(OUT/'status.json')['status']
    manifest = OUT/'archive-files.json'
    save(manifest, {'schema':'research_test_files.v1','files':[{'path':name,'role':role,'retention':'core'}
                                      for name,role in ROLES.items() if (OUT/name).is_file()]})
    run = read(OUT/'registration.json')['id']
    receipt = archive.submit(run,manifest,status,'固定外部色卡坐标与原色词读出对既有原场的比较。缺测和未过门保留。')
    if not receipt['readback_verified'] or receipt['archive_state']!='server_verified':
        raise ValueError('private receipt did not verify')
    readback(center,OUT,run,receipt)
    check_sealed(center)
    print(status,run,len(receipt['artifacts']),receipt['receipt_sha256'],flush=True)


def main(archive_only):
    center, archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    check_sealed(center)
    if archive_only:
        finish(center,archive)
        return
    checked_dir(OUT,128*2**20,operation='复用色卡坐标与无档案模型原场')
    if (OUT/'registration.json').is_file():
        raise ValueError('already registered; resume with --archive-only')
    OUT.mkdir(parents=True,exist_ok=True)
    search(archive)
    sources = verify_sources(archive)
    value = freeze_coordinates()
    all_parameters = weights(value['word_token_ids'])
    begin(archive,sources,value,all_parameters[-1])
    try:
        analyse(all_parameters[:-1],value)
    except (ValueError, KeyError, OSError, AssertionError) as error:
        if not (OUT/'case_results.json').is_file():
            save(OUT/'case_results.json',{'cases':[],'error':str(error)})
        save(OUT/'conclusion.json',{'full_gate_passed':False,'error':str(error),'new_model_forwards':0})
        save(OUT/'status.json',{'status':'failed','failure':str(error)})
        log(f'Error: {error}')
        finish(center,archive)
        raise
    save(OUT/'status.json',{'status':'completed','new_model_forwards':0})
    finish(center,archive)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-only',action='store_true')
    main(parser.parse_args().archive_only)
