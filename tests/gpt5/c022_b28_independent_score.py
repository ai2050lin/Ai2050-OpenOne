"""Score the approved B28 prediction, matching regimes using calibration families only."""

from hashlib import sha256

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from c022_b20_successor_score import signed_ulp
from c022_lockbox_native import SEED, TARGET_UNIT, ridge
from deploy.fleet_checker import _ranks, spearman
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.mechanism_trace import unbits
from shared.dist_protocol.test_archive import digest


PRIMARY = 'b28_product'
BASELINES = ('constant', 'frame', 'text_frame', 'text_frame_rms', 'b38_product')
FRAMES = ('museum', 'field')
RULES = {'primary': PRIMARY, 'control_n': 20, 'seed': SEED, 'alpha': 1,
         'primary_baselines': list(BASELINES), 'norm_rms_ratio': [.8, 1.25], 'cosine_max_delta': .10,
         'branch_turn': -1.27846, 'branch_or_sign_max_fraction_delta': .10, 'paired_bootstrap_n': 10000,
         'margin': .05, 'calibration_min_rho': .30, 'calibration_frame_min_rho': .10,
         'independent_min_rho': .70, 'independent_frame_min_rho': .50, 'distinct_truth_min': 4,
         'same_shape_gu_and_fp64_directional_ulp_plus': 1e-4, 'same_shape_product_exact': True}


def capture_arrays(directory):
    planned, facts = (read(directory / name) for name in ('questions.json', 'captured-cases.json'))
    if len(facts) != len(planned) or len({r['family_id'] for r in facts}) != len(planned):
        raise ValueError('incomplete independent genus coverage')
    for plan, fact in zip(planned, facts, strict=True):
        keys = (('item_id', 'case_id'), ('family_id', 'family_id'), ('frame', 'frame'), ('position', 'position'),
                ('last_input_token_id', 'input_token_id'), ('input_ids_sha256', 'input_ids_sha256'))
        if any(plan[a] != fact[b] for a, b in keys):
            raise ValueError('a native case no longer matches the frozen identity, input or position')
    with np.load(directory / 'weight-geometry.npz', allow_pickle=False) as arrays:
        geometry = {name: arrays[name].copy() for name in arrays.files}
    groups = []
    for tag in ('native', 'projections'):
        slices = {}
        for k in range(len(facts)//8):
            with np.load(directory / f'{tag}-{k:02d}.npz', allow_pickle=False) as arrays:
                for key in arrays.files:
                    slices.setdefault(key, []).append(arrays[key].copy())
        groups.append({key: np.concatenate(values) for key, values in slices.items()})
    native, projection_words = groups
    if native['case_ids'].tolist() != [r['case_id'] for r in facts]:
        raise ValueError('native BF16 array order differs from the frozen genus order')
    projection = {key: unbits(values).astype(np.float64) for key, values in projection_words.items()}
    if any(not np.isfinite(values).all() for values in projection.values()):
        raise ValueError('non-finite B28 or B38 projections')
    bits = native['b39_gu_bf16']
    gu = unbits(bits).astype(np.float64)
    replay = unbits(native['b39_gu_recomputed_bf16']).astype(np.float64)
    direct = unbits(native['b39_norm_bf16']).astype(np.float64) @ unbits(geometry['target_weights_bf16']).astype(np.float64).T
    target = unbits(native['b39_target_bf16']).astype(np.float64)
    if not (np.isfinite(target).all() and np.isfinite(gu).all()):
        raise ValueError('non-finite native B39 readout')
    ok = (np.isfinite(direct).all(axis=1) & np.isfinite(replay).all(axis=1)
          & (np.abs(replay-gu) <= signed_ulp(bits, replay-gu)).all(axis=1)
          & (np.abs(direct-gu) <= signed_ulp(bits, direct-gu)).all(axis=1)
          & (native['b39_target_bf16'] == native['b39_product_recomputed_bf16']))
    frames = np.asarray([row['frame'] for row in facts])
    frame = (frames == 'museum').astype(np.float64)[:, None]
    text = np.column_stack((np.asarray([row['text_features'] for row in facts]), frame))
    state = unbits(native['b28_last_bf16']).astype(np.float64)
    rms = np.sqrt(np.mean(state**2, axis=1))
    base = np.column_stack((text, rms))
    g28 = projection['b28_g_bf16'][:, TARGET_UNIT]
    u28 = projection['b28_u_bf16'][:, TARGET_UNIT]
    p28 = projection['b28_product_bf16'][:, TARGET_UNIT]
    g38, u38, p38 = (projection[f'b38_{term}_bf16'] for term in ('g', 'u', 'product'))
    for i, fact in enumerate(facts):
        fact.update(native_truth=float(target[i]), b39_gu=gu[i].tolist(), b39_gu_same_shape=replay[i].tolist(),
                    b39_gu_fp64_dot=direct[i].tolist(), b39_gu_fp64_error=(direct[i]-gu[i]).tolist(),
                    b39_gu_passed=bool(ok[i]), b28_rms=float(rms[i]), b28_gu=[float(g28[i]), float(u28[i])],
                    b38_gu=[float(g38[i]), float(u38[i])], b28_product=float(p28[i]), b38_product=float(p38[i]))
    features = {'frame': frame, 'text_frame': text, 'text_frame_rms': base,
                PRIMARY: np.column_stack((base, p28)), 'b38_product': np.column_stack((base, p38)),
                'b28_separate_gu': np.column_stack((base, g28, u28)), 'b38_separate_gu': np.column_stack((base, g38, u38)),
                'swap_gate28_u38': np.column_stack((base, g28*expit(g28)*u38)),
                'swap_gate38_u28': np.column_stack((base, g38*expit(g38)*u28))}
    return facts, target, frames, ok, geometry, projection, features


def matched_pairs(geometry, projected, rows, fold):
    g, u = (projected[f'b28_{name}_bf16'][rows] for name in ('g', 'u'))
    metrics = [geometry['g_norm'], geometry['u_norm'], np.sqrt(np.mean(g*g, axis=0)), np.sqrt(np.mean(u*u, axis=0))]
    masks = [(value >= .8 * value[TARGET_UNIT]) & (value <= 1.25 * value[TARGET_UNIT]) for value in metrics]
    angle = np.abs(geometry['cosine'] - geometry['cosine'][TARGET_UNIT]) <= .10
    branch = np.count_nonzero(g < RULES['branch_turn'], axis=0)
    u_negative = np.count_nonzero(u < 0, axis=0)
    # Integer comparisons keep exact 10%-boundary occupancy matches.
    branch_ok = 10*np.abs(branch-branch[TARGET_UNIT]) <= len(g)
    u_ok = 10*np.abs(u_negative-u_negative[TARGET_UNIT]) <= len(u)
    initial = np.logical_and.reduce([angle, *masks])
    final = initial & branch_ok & u_ok
    final[TARGET_UNIT] = False
    initial[TARGET_UNIT] = False
    eligible = sorted(np.flatnonzero(final).tolist(),
                      key=lambda unit: sha256(f'{SEED}:{fold}:b28-gu:{unit}'.encode()).digest())
    return eligible[:RULES['control_n']], {'eligible': len(eligible), 'before_branch_and_sign': int(initial.sum()),
         'target_g_projection_rms': float(metrics[2][TARGET_UNIT]), 'target_u_projection_rms': float(metrics[3][TARGET_UNIT]),
         'target_g_rms_norm_caliper_base_n': int(masks[2].sum()), 'target_u_rms_caliper_base_n': int(masks[3].sum()),
         'target_branch_count': int(branch[TARGET_UNIT]), 'target_u_negative_count': int(u_negative[TARGET_UNIT]),
         'training_families': len(g)}


def controlled_features(features, products, units):
    base = features['text_frame_rms']
    return features | {f'pair_{k:02d}': np.column_stack((base, products[:, unit]))
                       for k, unit in enumerate(units, 1)}


def scores(predictions, y, frames):
    return {name: {'rho': 0. if name == 'constant' else spearman(pred, y),
                   'mae': float(np.mean(np.abs(pred-y))),
                   'frames': {frame: spearman(pred[frames == frame], y[frames == frame]) for frame in FRAMES}}
            for name, pred in predictions.items()}


def primary_gate(predictions, y, frames, stage):
    table = scores(predictions, y, frames)
    comparable = [key for key in predictions if key in BASELINES or key.startswith('pair_')]
    if len(comparable) != len(BASELINES) + RULES['control_n'] or any(table[k]['rho'] is None for k in (PRIMARY, *comparable)):
        return {'gate_passed': False, 'failure': 'a frozen primary or matched baseline rank is undefined', 'scores': table}
    winner = max(comparable, key=lambda name: table[name]['rho'])
    best = table[winner]['rho']
    floor = RULES[f'{stage}_min_rho']
    threshold = max(floor, best + RULES['margin'])
    primary = table[PRIMARY]
    reasons = []
    if primary['rho'] < threshold:
        reasons.append('frozen pooled rank margin failed')
    if any(value is None or value < RULES[f'{stage}_frame_min_rho'] for value in primary['frames'].values()):
        reasons.append('frozen within-frame rank floor failed')
    return {'gate_passed': not reasons, 'failure': ' / '.join(reasons) or None, 'scores': table,
            'strongest_control': winner, 'strongest_control_rho': best, 'threshold': threshold,
            'primary_rho': primary['rho'], 'primary_frames': primary['frames']}


def retain_case_predictions(facts, predictions, y, diagnostic=False):
    real = np.asarray(_ranks(y))
    label = 'diagnostic_predictions_without_all_matched_controls' if diagnostic else 'predictions'
    errors = {key: np.abs(np.asarray(_ranks(pred))-real) for key, pred in predictions.items()}
    for i, row in enumerate(facts):
        row[label] = {key: float(pred[i]) for key, pred in predictions.items()}
        row['absolute_rank_errors'] = {key: float(err[i]) for key, err in errors.items()}


def calibration(directory, facts, y, frames, geometry, projected, features):
    n = len(y)
    indices = np.arange(n)
    matches = [matched_pairs(geometry, projected, indices != i, row['family_id']) for i, row in enumerate(facts)]
    all_units, pool = matched_pairs(geometry, projected, indices, 'all-calibration')
    complete = len(all_units) == RULES['control_n'] and all(len(units) == RULES['control_n'] for units, _ in matches)
    analysis = {'match_pool_full': pool, 'all_calibration_control_units': all_units,
                'folds': [{'family_id': row['family_id'], 'match': info, 'control_units': units}
                          for row, (units, info) in zip(facts, matches, strict=True)]}
    predictions = {'constant': np.empty(n)}
    for i, (units, _) in enumerate(matches):
        train = indices != i
        matrices = controlled_features(features, projected['b28_product_bf16'], units) if complete else features
        predictions['constant'][i] = y[train].mean()
        for key, matrix in matrices.items():
            w, b = ridge(matrix[train], y[train])
            predictions.setdefault(key, np.empty(n))[i] = matrix[i] @ w + b
    retain_case_predictions(facts, predictions, y, diagnostic=not complete)
    if not complete:
        return analysis | {'gate_passed': False, 'failure': 'fewer than twenty eligible controls in a frozen fold or full calibration',
                           'diagnostic_scores_without_all_matched_controls': scores(predictions, y, frames)}
    analysis.update(primary_gate(predictions, y, frames, 'calibration'))
    if analysis['gate_passed']:
        models = {}
        for key, matrix in controlled_features(features, projected['b28_product_bf16'], all_units).items():
            w, b = ridge(matrix, y)
            models[key] = {'weights': w.tolist(), 'bias': b}
        save(directory / 'frozen-program.json', {'rule_sha256': digest(RULES), 'matched_units': all_units,
             'models': models, 'constant': float(y.mean()), 'calibration_families': [r['family_id'] for r in facts]})
    return analysis


def bootstrap_gap(predictions, y, frames):
    names = [PRIMARY] + [name for name in predictions if name in BASELINES[1:] or name.startswith('pair_')]
    matrix = np.array([predictions[name] for name in names])
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(frames == name) for name in FRAMES]
    draws = np.concatenate([rng.choice(g, (RULES['paired_bootstrap_n'], len(g)), replace=True) for g in groups], axis=1)
    gaps = []
    for i in range(0, len(draws), 250):
        sample = draws[i:i+250]
        yr = rankdata(y[sample], axis=-1)
        pr = rankdata(matrix[:, sample], axis=-1)
        yr -= yr.mean(axis=-1, keepdims=True)
        pr -= pr.mean(axis=-1, keepdims=True)
        norms = np.linalg.norm(pr, axis=-1) * np.linalg.norm(yr, axis=-1)
        if np.any(norms[0] == 0):
            raise ValueError('a paired resampling replicate has undefined primary rank')
        numerator = (pr*yr).sum(axis=-1)
        rho = np.divide(numerator, norms, out=np.zeros_like(numerator), where=norms != 0)
        gaps.extend((rho[0] - np.maximum(0., rho[1:].max(axis=0))).tolist())
    return np.quantile(gaps, (.025, .975)).tolist(), gaps


def independent(directory, facts, y, frames, projected, features):
    program = read(directory / 'frozen-program.json')
    assert program['rule_sha256'] == digest(RULES) and len(program['matched_units']) == RULES['control_n']
    assert not {r['family_id'] for r in facts} & set(program['calibration_families'])
    predictions = {'constant': np.full(len(y), program['constant'])}
    matrices = controlled_features(features, projected['b28_product_bf16'], program['matched_units'])
    for key, model in program['models'].items():
        predictions[key] = matrices[key] @ np.asarray(model['weights']) + model['bias']
    retain_case_predictions(facts, predictions, y)
    result = primary_gate(predictions, y, frames, 'independent')
    try:
        interval, draws = bootstrap_gap(predictions, y, frames)
        np.savez(directory / 'bootstrap.npz', paired_gains=np.asarray(draws))
    except ValueError:
        interval = None
    result['paired_gap_ci95'] = interval
    if interval is None or interval[0] <= 0:
        result['gate_passed'] = False
        result['failure'] = (result['failure'] + ' / ' if result['failure'] else '') + 'paired rank-gain lower confidence bound failed'
    return result


def score(directory, stage):
    facts, y, frames, checks, geometry, projected, features = capture_arrays(directory)
    n = {'calibration': 40, 'independent': 80}[stage]
    if len(facts) != n or any(int((frames == frame).sum()) != n//2 for frame in FRAMES):
        raise ValueError('the approval requires complete and balanced case coverage')
    if not checks.all() or len(np.unique(y)) < RULES['distinct_truth_min']:
        result = {'gate_passed': False, 'failure': 'native G/U identity, BF16 product or distinct target floor failed'}
    elif stage == 'calibration':
        result = calibration(directory, facts, y, frames, geometry, projected, features)
    else:
        result = independent(directory, facts, y, frames, projected, features)
    result.update(n=n, native_gate_n=int(checks.sum()), distinct_truth=int(len(np.unique(y))),
                  max_fp64_gu_error=max(abs(v) for row in facts for v in row['b39_gu_fp64_error']))
    save(directory / 'case_results.json', facts)
    save(directory / 'conclusion.json', result)
    return result
