"""Evaluate the approved B38 predictor and its fixed controls on C022 genera."""

from hashlib import sha256

import numpy as np
from scipy.stats import rankdata

from c022_lockbox_native import SEED, TARGET_UNIT, matched_units, ridge
from deploy.fleet_checker import spearman
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.mechanism_trace import unbits
from shared.dist_protocol.test_archive import file_sha


FROZEN_RULES = {'primary': 'b38_gu', 'minimum_calibration': .30, 'minimum_confirmation': .70,
                'margin': .05, 'minimum_each_confirmation_frame': .50, 'alpha': 1,
                'pair_bootstrap_draws': 10000, 'seed': SEED, 'distinct_truth_minimum': 4,
                'comparison_pairs': 20, 'match_ratio': [.8, 1.25], 'match_cosine_abs_delta': .10,
                'technical_gu_slack': 1e-4, 'b20_diagnostic_coords': [2320, 4699, 1666]}
EQUAL_BASES = ('constant', 'b20_length_rms', 'b38_text_rms')


def signed_ulp(ref_bits, delta):
    bits = np.asarray(ref_bits, dtype=np.uint16)
    reference = unbits(bits).astype(np.float64)
    negative = reference < 0
    same_sign = bits & np.uint16(0x8000)
    magnitude = (bits & np.uint16(0x7fff)).astype(np.int32)
    sign_step = np.where((delta >= 0) == negative, -1, 1)
    immediate = np.where(magnitude == 0, np.where(delta >= 0, 1, 0x8001),
                         same_sign | (magnitude + sign_step)).astype(np.uint16)
    return np.abs(unbits(immediate).astype(np.float64) - reference) + FROZEN_RULES['technical_gu_slack']


def load_captures(directory):
    planned, facts = (read(directory / name) for name in ('questions.json', 'captured-cases.json'))
    if len(facts) != len(planned) or len({r['family_id'] for r in facts}) != len(planned):
        raise ValueError('incomplete independent genus coverage')
    if [r['item_id'] for r in planned] != [r['case_id'] for r in facts]:
        raise ValueError('native rows do not align with the frozen question order')
    with np.load(directory / 'weight-geometry.npz', allow_pickle=False) as src:
        geo = {key: src[key].copy() for key in src.files}
    native_all, derived_all = {}, {}
    for batch in range(len(facts)//8):
        for word, dest in (('native', native_all), ('projections', derived_all)):
            with np.load(directory / f'{word}-{batch:02d}.npz', allow_pickle=False) as src:
                for key in src.files:
                    dest.setdefault(key, []).append(src[key].copy())
    native = {key: np.concatenate(vals) for key, vals in native_all.items()}
    derived = {key: unbits(np.concatenate(vals)).astype(np.float64) for key, vals in derived_all.items()}
    if native['case_ids'].tolist() != [r['case_id'] for r in facts]:
        raise ValueError('raw BF16 array identities differ')
    if any(not np.isfinite(vals).all() for vals in derived.values()):
        raise ValueError('upstream projected values are not finite')
    gu_bits = native['b39_gu_bf16']
    actual_gu = unbits(gu_bits).astype(np.float64)
    replay_gu = unbits(native['b39_gu_recomputed_bf16']).astype(np.float64)
    target_rows = unbits(geo['target_weights_bf16']).astype(np.float64)
    direct_gu = unbits(native['b39_norm_bf16']).astype(np.float64) @ target_rows.T
    same_shape_tol = signed_ulp(gu_bits, replay_gu - actual_gu)
    direct_tol = signed_ulp(gu_bits, direct_gu - actual_gu)
    b39 = unbits(native['b39_middle_bf16']).astype(np.float64)
    truth = b39[:, TARGET_UNIT]
    technical = (np.isfinite(actual_gu).all(axis=1) & np.isfinite(direct_gu).all(axis=1)
                 & np.all(np.abs(replay_gu - actual_gu) <= same_shape_tol, axis=1)
                 & np.all(np.abs(direct_gu - actual_gu) <= direct_tol, axis=1)
                 & (native['b39_middle_bf16'][:, TARGET_UNIT] == native['b39_product_recomputed_bf16']))
    states = {layer: unbits(native[f'b{layer}_last_bf16']).astype(np.float64) for layer in (20, 28, 36, 38)}
    rms = {layer: np.sqrt(np.mean(x*x, axis=1)) for layer, x in states.items()}
    text = np.asarray([r['text_features'] for r in facts], dtype=np.float64)
    normalized = states[20] / np.linalg.norm(states[20], axis=1)[:, None]
    for i, item in enumerate(facts):
        item.update(truth=float(truth[i]), native_gu=actual_gu[i].tolist(), native_same_shape_gu=replay_gu[i].tolist(),
                    float64_dot_gu=direct_gu[i].tolist(), float64_dot_delta=(direct_gu[i]-actual_gu[i]).tolist(),
                    float64_dot_tolerance=direct_tol[i].tolist(), technical_gate_passed=bool(technical[i]),
                    b38_predicted_gu=[float(derived['b38_g_bf16'][i, TARGET_UNIT]), float(derived['b38_u_bf16'][i, TARGET_UNIT])],
                    layer_rms={str(layer): float(r[i]) for layer, r in rms.items()})
    x = {'b20_length_rms': np.column_stack((text[:, 0], rms[20])),
         'b38_text_rms': np.column_stack((text, rms[38]))}
    x['b38_gu'] = np.column_stack((x['b38_text_rms'], derived['b38_product_bf16'][:, TARGET_UNIT]))
    x['b20_three_coordinates'] = np.column_stack((text, rms[20], normalized[:, FROZEN_RULES['b20_diagnostic_coords']]))
    for i, layer in enumerate((20, 28, 36)):
        x[f'b{layer}_gu'] = np.column_stack((text, rms[layer], derived['earlier_product_bf16'][:, i]))
    return facts, truth, technical, geo, x, derived, b39


def matching(geo, derived, indices, fold_id):
    g_rms = np.sqrt(np.mean(derived['b38_g_bf16'][indices]**2, axis=0))
    u_rms = np.sqrt(np.mean(derived['b38_u_bf16'][indices]**2, axis=0))
    limit = np.asarray([geo['g_norm'], geo['u_norm'], g_rms, u_rms], dtype=np.float64)
    reference = limit[:, TARGET_UNIT]
    masks = [(v >= .8 * x) & (v <= 1.25 * x) for v, x in zip(limit, reference)]
    angle = np.abs(geo['cosine'] - geo['cosine'][TARGET_UNIT]) <= .10
    eligible = np.flatnonzero(np.logical_and.reduce(masks + [angle]))
    units = sorted((int(i) for i in eligible if i != TARGET_UNIT),
                   key=lambda i: sha256(f'{SEED}:{fold_id}:pair:{i}'.encode()).digest())
    return units[:20], {'eligible': len(units), 'g_norm_matches': int(masks[0].sum()),
                       'u_norm_matches': int(masks[1].sum()), 'g_rms_matches': int(masks[2].sum()),
                       'u_rms_matches': int(masks[3].sum()), 'cosine_matches': int(angle.sum()),
                       'target_g_projection_rms': float(reference[2]), 'target_u_projection_rms': float(reference[3])}


def predictors(x, projected, b39, pair_units, late_units):
    result = dict(x)
    dual = projected['b38_product_bf16']
    for rank, unit in enumerate(pair_units, 1):
        result[f'pairs_{rank:02d}'] = np.column_stack((x['b38_text_rms'], dual[:, unit]))
    for rank, unit in enumerate(late_units, 1):
        result[f'late_b39_{rank:02d}'] = b39[:, unit:unit+1]
    return result


def metrics(p, y):
    return {key: {'spearman': 0. if key == 'constant' else spearman(value, y),
                  'mae': float(np.mean(np.abs(value - y)))} for key, value in p.items()}


def pref(values):
    names = [name for name in values if name in EQUAL_BASES or name.startswith('pairs_')]
    return max(names, key=lambda name: values[name]['spearman'])


def summary(prediction, y, floor):
    result = metrics(prediction, y)
    if any(data['spearman'] is None for name, data in result.items()
           if name in EQUAL_BASES or name == 'b38_gu' or name.startswith('pairs_')):
        return {'gate_passed': False, 'failure': 'frozen prediction or control has degenerate rank', 'scores': result}
    top = pref(result)
    score = result['b38_gu']['spearman']
    threshold = max(floor, result[top]['spearman'] + .05)
    return {'scores': result, 'primary_spearman': score, 'strongest_control': top,
            'strongest_control_spearman': result[top]['spearman'], 'threshold': threshold,
            'gate_passed': score >= threshold, 'failure': None if score >= threshold else 'frozen rank margin failed'}


def calibration(directory, facts, y, geo, x, projected, b39):
    n = len(facts)
    indices = np.arange(n)
    diagnoses = []
    folds = [matching(geo, projected, indices != i, item['family_id']) for i, item in enumerate(facts)]
    all_pairs, pool = matching(geo, projected, indices, 'all-calibration')
    for item, (controls, diag) in zip(facts, folds):
        diagnoses.append({'heldout_family': item['family_id'], 'dual_control_units': controls, **diag})
    result = {'dual_matching_full': pool, 'fold_controls': diagnoses}
    if len(all_pairs) != 20 or any(len(controls) != 20 for controls, _ in folds):
        diagnostics = {key: np.empty(n) for key in x}
        for i, item in enumerate(facts):
            train = indices != i
            for key, matrix in x.items():
                weights, bias = ridge(matrix[train], y[train])
                diagnostics[key][i] = matrix[i] @ weights + bias
            item['diagnostic_predictions_without_matched_controls'] = {key: float(pred[i]) for key, pred in diagnostics.items()}
        result['diagnostic_scores_without_matched_controls'] = metrics(diagnostics, y)
        return result | {'gate_passed': False, 'failure': 'fewer than twenty matched G/U pairs in a frozen calibration fold or full calibration'}
    predictions = {}
    for i, item in enumerate(facts):
        train = indices != i
        pair_units, _ = folds[i]
        late = matched_units(b39[train], item['family_id'])
        diagnoses[i]['late_control_units'] = late
        for key, matrix in predictors(x, projected, b39, pair_units, late).items():
            w, bias = ridge(matrix[train], y[train])
            predictions.setdefault(key, np.empty(n))[i] = matrix[i] @ w + bias
        predictions.setdefault('constant', np.empty(n))[i] = y[train].mean()
    result.update(summary(predictions, y, .30))
    for i, row in enumerate(facts):
        row['predictions'] = {key: float(val[i]) for key, val in predictions.items()}
        row['primary_residual_error'] = float(predictions['b38_gu'][i] - y[i])
    if result['gate_passed']:
        late = matched_units(b39, 'all-calibration')
        coefficients = {}
        for key, matrix in predictors(x, projected, b39, all_pairs, late).items():
            weights, bias = ridge(matrix, y)
            coefficients[key] = {'weights': weights.tolist(), 'bias': bias}
        save(directory / 'frozen-program.json', {'method': FROZEN_RULES, 'pair_units': all_pairs, 'late_units': late,
             'coefficients': coefficients, 'constant': float(y.mean()),
             'calibration_cases_sha256': file_sha(directory / 'captured-cases.json')})
    return result


def bootstrap(pred, y, frames):
    names = ['b38_gu'] + [name for name in pred if name in EQUAL_BASES[1:] or name.startswith('pairs_')]
    p = np.array([pred[name] for name in names])
    gen = np.random.default_rng(SEED)
    strata = [np.flatnonzero(frames == tag) for tag in ('museum', 'field')]
    count = FROZEN_RULES['pair_bootstrap_draws']
    subs = np.concatenate([gen.choice(group, (count, len(group)), replace=True) for group in strata], axis=1)
    gains = []
    for start in range(0, count, 250):
        draw = subs[start:start+250]
        ys = rankdata(y[draw], axis=-1)
        ys -= ys.mean(axis=-1, keepdims=True)
        ps = rankdata(p[:, draw], axis=-1)
        ps -= ps.mean(axis=-1, keepdims=True)
        denom = np.linalg.norm(ys, axis=-1) * np.linalg.norm(ps, axis=-1)
        if np.any(denom == 0):
            raise ValueError('bootstrap rank degenerate in a frozen resample')
        estimates = np.sum(ps * ys, axis=-1) / denom
        gains.extend((estimates[0] - np.maximum(0, np.max(estimates[1:], axis=0))).tolist())
    return np.quantile(gains, (.025, .975)).tolist(), gains


def confirmation(directory, facts, y, x, projected, b39):
    program = read(directory / 'frozen-program.json')
    assert program['method'] == FROZEN_RULES
    pred = {'constant': np.full(len(y), program['constant'])}
    matrices = predictors(x, projected, b39, program['pair_units'], program['late_units'])
    for key, model in program['coefficients'].items():
        pred[key] = matrices[key] @ np.asarray(model['weights']) + model['bias']
    result = summary(pred, y, .70)
    frames = np.asarray([r['frame'] for r in facts])
    each = {frame: spearman(pred['b38_gu'][frames == frame], y[frames == frame]) for frame in ('museum', 'field')}
    try:
        interval, gains = bootstrap(pred, y, frames)
        np.savez(directory / 'bootstrap.npz', gain=gains)
    except ValueError:
        interval = None
    for i, row in enumerate(facts):
        row['predictions'] = {key: float(value[i]) for key, value in pred.items()}
        row['primary_residual_error'] = float(pred['b38_gu'][i] - y[i])
    result['frame_spearman'] = each
    result['paired_gain_ci95'] = interval
    if not (result['gate_passed'] and all(v is not None and v >= .50 for v in each.values())
            and interval is not None and interval[0] > 0):
        result['gate_passed'] = False
        result['failure'] = result['failure'] or 'frozen sentence-frame or paired bootstrap criterion failed'
    return result


def score(directory, stage):
    facts, y, technical, geo, x, projected, b39 = load_captures(directory)
    result = {'gate_passed': False, 'failure': None}
    if not technical.all() or not np.isfinite(b39).all() or len(np.unique(y)) < 4:
        result['failure'] = 'native G/U or product numerical identity failed, or truth is degenerate'
    else:
        try:
            result = (calibration(directory, facts, y, geo, x, projected, b39) if stage == 'calibration'
                      else confirmation(directory, facts, y, x, projected, b39))
        except ValueError as exc:
            result['failure'] = str(exc)
    result.update(n=len(y), gu_native_gate_n=int(technical.sum()), distinct_targets=int(len(np.unique(y))),
                  endpoint='B39/U5605', truth_range=[float(y.min()), float(y.max())])
    save(directory / 'case_results.json', facts)
    save(directory / 'conclusion.json', result)
    return result
