"""Replay archived residuals to screen an early, reusable white/gray axis."""

from collections import defaultdict
from pathlib import Path
import shutil
from time import monotonic
from urllib.parse import urlencode

import numpy as np
from scipy.stats import rankdata, spearmanr

from colour_designer_source_inventory import receipt_metadata
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
from white_source_shape_community_discovery import BASELINE, FIELD_OUT, RULES_OUT, STABLE
from white_source_shape_field_preflight import lines


OUT = FIELD_OUT.parent / 'white_relay_cross_source_residual_v1'
SCRIPT = Path(__file__)
METHOD = 'white-relay-cross-source-residual.v1'
RUN = 'white-relay-cross-source-residual-v1'
SITES = ('noun_last', 'actual_attribute', 'answer_prefix_last')
ARMS = ('recall', 'shape', 'copy', 'foil')
EARLY = tuple(range(4, 33, 4))
RULES = {
    'cohort': 'Opened 30 frame-0 fit families, 16 other open families evaluated in both frames. The 2 adverse families remain descriptive and never fit the model. No original confirm/lockbox access.',
    'axis': 'At archived residual index k (input to block Bk, or index 40 after B39), independently L2 normalize every raw residual vector. Direction is the unit mean of within-family (white copy minus gray foil) differences at answer-prefix last in fit frame 0. The same direction is applied to all three readout positions at that k.',
    'target': 'Natural recall white-group minus gray-group logsumexp margin already stored for this identical prompt. At noun last use recall projection (verify exact equality across arms); at later sites use recall minus same-object shape projection. Also retain all single-arm coordinates, so a common shape/recall signal remains visible.',
    'control': 'Compare fit mean, length ridge (noun tokens, noun characters and relative position), and token-identity kernel ridge on unit noun embedding and length. All baselines use fit frame 0 only. Verify per-family identical noun prefix and residual of all four arms; copy and foil prompts must differ by exactly one token. Shape lacks external truth.',
    'freeze': 'Within fit frame 0 choose one layer per site from residual indices 4,8,...,32 by largest leave-one-family-out Spearman, tie earlier. Each cross-fitted projection excludes the current family from its axis; monotonic affine calibration slope is constrained nonnegative. Full layer profile and index 40 are descriptive. Save selected axes, calibrations and hashes before reading evaluation residuals or margins.',
    'screen': 'At each selected site both held-out frames must have rho >= .40, MAE >=10% lower than the best of the fixed baselines and at least 13/16 held-out white-copy scores above gray-foil scores at answer-prefix last. Require family-cluster one-sided permutation p <= .05/3 for mean rank correlation across both frames (9999 fixed draws, same family permutation in both). Screening on already exposed stimuli nominates paths only; cannot identify a causal edge or storage.',
}


def log(message):
    print(message, flush=True)
    with (OUT / 'runtime.log').open('a', encoding='utf-8') as stream:
        print(message, file=stream, flush=True)


def prepare(client, center):
    queries = {}
    for kind, term in [('method', METHOD), ('q', '物名中继'), ('q', '白色中继'),
                       ('q', '颜色坐标'), ('q', '白色回忆'), ('q', '读写分解')]:
        page = client.request('/runs?' + urlencode({kind: term, 'limit': 100}))
        queries[term] = {'total': page['total'], 'ids': [r['id'] for r in page['items']]}
    if queries[METHOD]['total']:
        raise ValueError('This archived analysis already exists')
    index = read(FIELD_OUT / 'case_results.json')
    shards = sorted({row['artifact'] for row in index if 'artifact' in row})
    inputs = ('case_results.json', 'questions.jsonl', 'protocol.json', 'conclusion.json')
    if not read(FIELD_OUT / 'readback.json')['all_objects_read_back']:
        raise ValueError('Open residual archive has not been independently read back')
    log(f'Verifying {len(shards)} shard hashes and source manifests before registration.')
    proofs = {
        'native': receipt_metadata(center, FIELD_OUT, (*inputs, *shards)),
        'rules': receipt_metadata(center, RULES_OUT, ('frozen-graph-rules.json',)),
        'reused_residual': receipt_metadata(center, BASELINE, ('native-00.npz',)),
        'reused_objective': receipt_metadata(center, STABLE, ('native-attribution-v2.npz',)),
    }
    split = read(RULES_OUT / 'frozen-graph-rules.json')['split']
    plan = read(FIELD_OUT / 'protocol.json')
    selection = dict(parents=proofs, rules=RULES, split=split, early_indices=EARLY, seed=370605)
    plan.update(title='白灰档案轴能否在物名、属性词及答词前预测无档案回忆',
                objective='用相同物名的白灰抄色对照定义内部方向，检查它在更早位置能否预测自然回忆。',
                principle='复用 BF16 残差，以同物白灰档案差分构造冻结方向，检查前缀、独立家族和形状对照。',
                hypothesis='早层有可复用的跨来源颜色读出，预测未拟合家族的白灰分差。',
                alternatives='显式颜色词、词形、共同形状活动、问法偏差或只在末层形成的颜色竞争。',
                criteria=RULES['screen'])
    plan['analysis'] = dict(method_version=METHOD, code_sha256=file_sha(SCRIPT), scoring_sha256=digest(selection),
                            selection=selection, required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    check = client.preflight(plan)
    origin = proofs['native']['run_id']
    if not any(row['run_id'] == origin and 'same_acquisition_key' in row['reasons'] for row in check['matches']):
        raise ValueError('Acquisition lineage did not match the verified native parent')
    reg = client.start(check, RUN, 'analysis_only', '从原场检验档案方向能否跨来源预测自然白色分差，不新增前向。', origin)
    if reg['plan_sha'] != digest(plan) or reg['preflight_id'] != check['preflight_id']:
        raise ValueError('Unexpected archive registration')
    save(OUT / 'registration.json', reg)
    save(OUT / 'protocol.json', plan)
    save(OUT / 'preflight.json', check)
    save(OUT / 'centre-search.json', dict(queries=queries, parents=proofs))
    shutil.copyfile(FIELD_OUT / 'questions.jsonl', OUT / 'questions.jsonl')


def load_panel(questions):
    index = defaultdict(list)
    for row in read(FIELD_OUT / 'case_results.json'):
        if row['case_id'] in questions:
            n = row.get('artifact')
            paths = (FIELD_OUT / n, FIELD_OUT / n) if n else (BASELINE / 'native-00.npz', STABLE / 'native-attribution-v2.npz')
            index[paths].append((row['artifact_row'], row['case_id']))
    data = {}
    start = monotonic()
    for (native, scores), rows in index.items():
        with np.load(native, allow_pickle=False) as f:
            raw, ids = f['residual'], f['ids'].tolist()
            values = f['objectives'] if scores == native else None
        if values is None:
            with np.load(scores, allow_pickle=False) as f:
                if f['ids'].tolist() != ids:
                    raise ValueError('Reused objective order changed')
                values = f['objectives']
        for idx, case in rows:
            if ids[idx] != case or case in data or raw.shape[1:] != (41, 3, 5120):
                raise ValueError('Archived case index or residual geometry differs')
            data[case] = ((raw[idx].astype(np.uint32) << 16).view(np.float32), float(values[idx, 1]))
        elapsed = monotonic() - start
        log(f'Residuals {len(data)}/{len(questions)}, {elapsed:.1f}s elapsed, {elapsed*(len(questions)-len(data))/len(data):.1f}s remaining.')
    if set(data) != set(questions):
        raise ValueError('Missing open input')
    panels = defaultdict(dict)
    for case, q in questions.items():
        panels[q['family_id'], q['frame']][q['arm']] = (q, *data[case])
    return panels


def unit(arr):
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.divide(arr, norm, out=np.zeros_like(arr), where=norm > 0)


def features(panels, keys):
    xs, targets, lengths = [], [], []
    for key in keys:
        packet = panels[key]
        q, x, y = packet['recall']
        prefix = q['input_ids'][:q['token_sites'][0]+1]
        for other, raw, _ in packet.values():
            if other['input_ids'][:other['token_sites'][0]+1] != prefix or not np.array_equal(raw[:,0], x[:,0]):
                raise ValueError(f'Noun identity control failed: {key}')
        a, b = (packet[arm][0]['input_ids'] for arm in ('copy','foil'))
        if len(a) != len(b) or sum(i != j for i, j in zip(a,b)) != 1:
            raise ValueError(f'White/gray prompt minimal-pair control failed: {key}')
        xs.append(np.stack([unit(packet[arm][1]) for arm in ARMS]))
        targets.append(y)
        lengths.append([len(q['noun']), len(q['noun_span']), q['token_sites'][0]])
    return np.stack(xs), np.array(targets), np.array(lengths,dtype=float)


def rho(x, y):
    return float(spearmanr(x,y).statistic) if np.ptp(x) and np.ptp(y) else 0.


def calibrate(x, y):
    centered = x - x.mean(axis=0)
    cov = np.einsum('i,ijk->jk', y-y.mean(), centered)
    var = np.square(centered).sum(axis=0)
    slope = np.maximum(0.,np.divide(cov, var, out=np.zeros_like(cov), where=var>1e-12))
    return y.mean()-slope*x.mean(axis=0), slope


def scores(x, axes):
    raw = np.einsum('nalsd,nld->nals', x, axes)
    signal = raw[:,0] - raw[:,1]
    signal[:,:,0] = raw[:,0,:,0]
    return raw, signal


def baselines(train_x, test_x, train_m, test_m, y):
    std = train_m.std(axis=0)
    mean = train_m.mean(axis=0)
    z, t = [(m-mean)/np.where(std>0,std,1) for m in (train_m,test_m)]
    delta = y-y.mean()
    f, g = train_x[:,0,0,0], test_x[:,0,0,0]
    k = f @ f.T + z @ z.T / 3
    cross = g @ f.T + t @ z.T / 3
    return {'fit_mean':np.full(len(t),y.mean()),
            'name_length_position': y.mean()+t@np.linalg.solve(z.T@z+np.eye(3),z.T@delta),
            'noun_embedding_and_length': y.mean()+cross@np.linalg.solve(k+.25*np.eye(len(y)),delta)}


def permutation_p(pred, actual):
    def scaled_ranks(values):
        return unit(np.stack([rankdata(f)-np.mean(rankdata(f)) for f in values]))
    p, y = scaled_ranks(pred), scaled_ranks(actual)
    observed = float((p*y).sum(axis=1).mean())
    rng = np.random.default_rng(370605)
    draws = np.stack([rng.permutation(y.shape[1]) for _ in range(9999)])
    null = np.einsum('fi,fdi->d',p,y[:,draws])/2
    return (1+int(np.sum(null>=observed-1e-12)))/10000


def analyse():
    split = read(OUT / 'protocol.json')['analysis']['selection']['split']
    fit, held = sorted(split['fit_families']), sorted(split['eval_families'])
    questions = {row['case_id']:row for row in lines(OUT / 'questions.jsonl')}
    other = sorted({q['family_id'] for q in questions.values()} - set(fit) - set(held))
    if (len(fit),len(held),len(other),len(questions)) != (30,16,2,384):
        raise ValueError('Unexpected archived panel or exposure split')
    train = load_panel({case:q for case,q in questions.items() if q['family_id'] in fit and q['frame']==0})
    train_x, y, lengths = features(train, [(f,0) for f in fit])
    d = train_x[:,2,:,2]-train_x[:,3,:,2]
    final = unit(d.sum(axis=0))
    loo = unit(d.sum(axis=0)[None,:,:]-d)
    _, crossfit = scores(train_x, loo)
    _, fitted_signal = scores(train_x, np.broadcast_to(final,loo.shape))
    intercept, slope = calibrate(fitted_signal, y)
    ranks = [[rho(crossfit[:,layer,site],y) for site in range(3)] for layer in range(41)]
    candidates = [max(EARLY,key=lambda k: (ranks[k][site],-k)) for site in range(3)]
    np.savez(OUT / 'fit-axes.npz', direction=final, intercept=intercept, slope=slope)
    save(OUT / 'frozen-candidates.json', dict(candidates=dict(zip(SITES,candidates)),
        axes_sha256=file_sha(OUT / 'fit-axes.npz'), fit_spearman=ranks, fit_families=fit, early_indices=EARLY))
    log(f'Frozen candidates by site at indices {candidates}; now reading other open families.')
    held_panels = load_panel({case:q for case,q in questions.items() if q['family_id'] not in fit})
    report, counts, cases = [], [], []
    predictions, actual = [], []
    for frame in (0,1):
        for cohort, families in [('evaluation',held),('adverse',other)]:
            keys = [(f,frame) for f in families]
            x, target, meta = features(held_panels, keys)
            raw, signal = scores(x, np.broadcast_to(final,(len(keys),*final.shape)))
            predicted = intercept + slope*signal
            simple = baselines(train_x,x,lengths,meta,y)
            copy_count = (raw[:,2,:,2]>raw[:,3,:,2]).sum(axis=0).tolist()
            for idx, key in enumerate(keys):
                row = held_panels[key]['recall'][0]
                cases.append(dict(case_id=row['case_id'], family=row['family_id'], noun=row['noun'], frame=frame,
                    archived_output=row['archived_output'], cohort=cohort, recall_margin=target[idx],
                    raw_axis_scores=raw[idx].tolist(), predicted_margin=predicted[idx].tolist(),
                    baseline={name:pred[idx] for name,pred in simple.items()}, independent_shape_truth=None))
            if cohort=='adverse':
                continue
            base_mae = {name:float(np.mean(np.abs(target-v))) for name,v in simple.items()}
            mean_best = min(base_mae.values())
            profile = [[dict(spearman=rho(predicted[:,k,s],target), mae=float(np.mean(np.abs(predicted[:,k,s]-target))))
                        for s in range(3)] for k in range(41)]
            report.append(dict(profiles=profile, baseline_mae=base_mae, strongest_baseline_mae=mean_best, frame=frame))
            counts.append(copy_count)
            predictions.append(np.stack([predicted[:,layer,s] for s,layer in enumerate(candidates)]))
            actual.append(target)
    gates = {}
    for s,layer in enumerate(candidates):
        p = permutation_p(np.stack(predictions)[:,s],np.stack(actual))
        checks = [report[j]['profiles'][layer][s] | {'correct_copy_order':counts[j][layer],
                  'baseline_mae':report[j]['strongest_baseline_mae']} for j in (0,1)]
        passed = p<=.05/3 and all(c['spearman']>=.4 and c['mae']<=.9*c['baseline_mae'] and c['correct_copy_order']>=13 for c in checks)
        gates[SITES[s]] = dict(residual_index=layer, frame_results=checks, p=p, passed=passed)
    write_questions(OUT / 'case_results.jsonl', cases)
    save(OUT / 'conclusion.json', dict(sites=SITES, arms=ARMS, screens=gates, profiles=report,
        held_families_per_frame=16, adverse_families=other, exact_prefix_pairs=3*(30+2*(16+2)), gpu_seconds=0,
        open_assessment=True, source_intervention=False, shape_truth=False))


def main():
    checked_dir(OUT,128*2**20,operation='白灰同物跨来源残差复算')
    client, center = Client(CENTER,token_file=TOKEN_FILE), Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT / 'registration.json').exists():
        prepare(client, center)
    if not (OUT / 'conclusion.json').exists():
        analyse()
    files = {'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
             'conclusion.json':'results','runtime.log':'log','fit-axes.npz':'evidence','frozen-candidates.json':'evidence'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    shutil.copyfile(SCRIPT,OUT / SCRIPT.name)
    files[SCRIPT.name] = 'script'
    manifest = OUT / 'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt = read(OUT / 'server-receipt.json') if (OUT / 'server-receipt.json').exists() else client.submit(RUN,manifest,'completed','开放白灰原场三位置的跨来源冻结方向预测。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__ == '__main__':
    main()
