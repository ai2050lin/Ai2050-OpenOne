"""Score the approved paired C022 panel without allowing a genus to cross a split."""

from hashlib import sha256

import numpy as np
from scipy.stats import rankdata

from preflight_c022_b28_genus_frame_transfer import GATES
from c022_b20_successor_score import signed_ulp
from c022_lockbox_native import TARGET_UNIT, ridge
from deploy.fleet_checker import spearman
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.mechanism_trace import unbits
from shared.dist_protocol.test_archive import digest


FRAMES = ('museum', 'field')
LAYERS = (28, 38)


def load_archive(directory, stage, *, expected_genera=None):
    questions = read(directory / 'questions.json')
    facts = read(directory / 'captured-cases.json')
    expected = (GATES['technical']['complete_paired_genera_each_stage'][stage]
                if expected_genera is None else expected_genera)
    if len(questions) != 2*expected or len(facts) != len(questions):
        raise ValueError('the approved paired rows are incomplete')
    keys = (('item_id', 'case_id'), ('family_id', 'family_id'), ('frame', 'frame'), ('position', 'position'),
            ('last_input_token_id', 'input_token_id'), ('input_ids_sha256', 'input_ids_sha256'))
    if any(q[a] != row[b] for q, row in zip(questions, facts, strict=True) for a, b in keys):
        raise ValueError('captured source identity, position, or tokenization differs from frozen questions')
    groups = {frame: {} for frame in FRAMES}
    for index, row in enumerate(facts):
        group = groups[row['frame']]
        if row['family_id'] in group:
            raise ValueError('duplicate genus in a sentence arm')
        group[row['family_id']] = index
    families = sorted(groups['museum'])
    if len(families) != expected or set(families) != groups['field'].keys():
        raise ValueError('one or both prompts do not belong to the same genus set')
    indices = {frame: np.asarray([groups[frame][g] for g in families]) for frame in FRAMES}
    same_pair_fields = ('family_id', 'taxon', 'n_tokens', 'position', 'last_input_token_id')
    if any(questions[i][key] != questions[j][key] for i, j in zip(*indices.values(), strict=True)
           for key in same_pair_fields):
        raise ValueError('length, position, or species identity differs inside a prompt pair')

    with np.load(directory / 'weight-geometry.npz', allow_pickle=False) as arrays:
        geometry = {key: arrays[key] for key in arrays.files}
    combined = []
    for prefix in ('native', 'projections'):
        batches = {}
        for batch in range(len(facts)//8):
            with np.load(directory / f'{prefix}-{batch:02d}.npz', allow_pickle=False) as data:
                for key in data.files:
                    batches.setdefault(key, []).append(data[key])
        combined.append({key: np.concatenate(parts) for key, parts in batches.items()})
    native, projections = combined
    if native['case_ids'].tolist() != [r['case_id'] for r in facts]:
        raise ValueError('native array ordering differs from frozen question ordering')
    projected = {key: unbits(bits).astype(np.float64) for key, bits in projections.items()}
    n_units = len(geometry['g_norm'])
    if any(a.shape != (len(facts), n_units) or not np.isfinite(a).all() for a in projected.values()):
        raise ValueError('a projected native field is non-finite or has the wrong shape')

    gu_bits = native['b39_gu_bf16']
    actual = unbits(gu_bits).astype(np.float64)
    same_shape = unbits(native['b39_gu_recomputed_bf16']).astype(np.float64)
    direct_dot = (unbits(native['b39_norm_bf16']).astype(np.float64)
                  @ unbits(geometry['target_weights_bf16']).astype(np.float64).T)
    target = unbits(native['b39_target_bf16']).astype(np.float64)
    exact = native['b39_target_bf16'] == native['b39_product_recomputed_bf16']
    good = (np.isfinite(actual).all(axis=1) & np.isfinite(target) & np.isfinite(same_shape).all(axis=1)
            & np.isfinite(direct_dot).all(axis=1) & exact
            & (np.abs(same_shape-actual) <= signed_ulp(gu_bits, same_shape-actual)).all(axis=1)
            & (np.abs(direct_dot-actual) <= signed_ulp(gu_bits, direct_dot-actual)).all(axis=1))
    if not np.isfinite(target).all() or not np.isfinite(actual).all():
        raise ValueError('the native target or G/U is non-finite')
    rms = np.sqrt(np.mean(unbits(native['b28_last_bf16']).astype(np.float64)**2, axis=1))
    base = np.column_stack((np.asarray([r['text_features'] for r in facts]), rms))
    if not np.isfinite(base).all():
        raise ValueError('a common predictor is non-finite')
    for i, row in enumerate(facts):
        row.update(native_truth=float(target[i]), b39_gu=actual[i].tolist(), b39_gu_same_shape=same_shape[i].tolist(),
                   b39_gu_fp64_dot=direct_dot[i].tolist(), b39_product_bit_exact=bool(exact[i]), b39_native_gate=bool(good[i]),
                   b39_y_bf16_word=int(native['b39_target_bf16'][i]), taxon=questions[i]['taxon'],
                   n_tokens=questions[i]['n_tokens'], b28_rms=float(rms[i]), predictions={})
        for layer in LAYERS:
            row[f'B{layer}_projection'] = {key: float(projected[f'b{layer}_{key}_bf16'][i, TARGET_UNIT])
                                         for key in ('g', 'u', 'product')}
    return facts, target, good, indices, families, geometry, projected, base


def matching(geometry, projections, selected, layer, frame):
    rules = GATES['matched_comparison']
    g, u = (projections[f'b{layer}_{key}_bf16'][selected] for key in ('g', 'u'))
    low, high = rules['g_u_weight_norm_and_projection_rms_ratio']
    metrics = [geometry['g_norm'], geometry['u_norm'], np.sqrt(np.mean(g*g, axis=0)), np.sqrt(np.mean(u*u, axis=0))]
    masks = [(x >= low*x[TARGET_UNIT]) & (x <= high*x[TARGET_UNIT]) for x in metrics]
    masks.append(np.abs(geometry['cosine'] - geometry['cosine'][TARGET_UNIT]) <= rules['weight_cosine_absolute_difference_max'])
    branch, sign = (test.sum(axis=0) for test in (g < rules['g_turn'], u < 0))
    max_count = rules['g_branch_and_u_sign_occupancy_difference_max'] * len(selected)
    masks.extend(np.abs(x-x[TARGET_UNIT]) <= max_count for x in (branch, sign))
    eligible = np.logical_and.reduce(masks)
    eligible[TARGET_UNIT] = False
    ordered = sorted(np.flatnonzero(eligible).tolist(),
                     key=lambda unit: sha256(f'{GATES["independent"]["bootstrap_seed"]}:{frame}:{layer}:{unit}'.encode()).digest())
    return ordered[:rules['pair_count_per_layer_per_source_frame']], len(ordered)


def predict_lofo(x, y, train, test):
    predictions = np.empty(len(test))
    for i, target in enumerate(test):
        indices = np.delete(train, i)  # Both arrays are aligned in the same genus order.
        w, b = ridge(x[indices], y[indices])
        predictions[i] = x[target] @ w + b
    return predictions


def metrics(predicted, actual):
    return {'rho': spearman(predicted, actual), 'mae': float(np.mean(np.abs(predicted-actual)))}


def retain(facts, indices, label, pred, actual):
    errors = np.abs(rankdata(pred) - rankdata(actual))
    for i, prediction, absolute_rank_error in zip(indices, pred, errors, strict=True):
        facts[i]['predictions'][label] = {'value': float(prediction), 'absolute_rank_error': float(absolute_rank_error)}


def product_design(base, projected, layer, unit):
    return np.column_stack((base, projected[f'b{layer}_product_bf16'][:, unit]))


def model_for(design, y, train):
    w, b = ridge(design[train], y[train])
    return {'weights': w.tolist(), 'bias': b}


def calibration(facts, y, indices, families, geometry, projection, base, directory):
    rules = GATES['calibration']
    exact_n = GATES['matched_comparison']['pair_count_per_layer_per_source_frame']
    fits, scores, passing = {}, {}, []
    for layer in LAYERS:
        name = f'B{layer}'
        native = product_design(base, projection, layer, TARGET_UNIT)
        fits[name], scores[name] = {}, {}
        for source, target in (FRAMES, FRAMES[::-1]):
            train, test = indices[source], indices[target]
            values = {}
            for tested_frame, tested_rows in ((source, train), (target, test)):
                native_pred = predict_lofo(native, y, train, tested_rows)
                base_pred = predict_lofo(base, y, train, tested_rows)
                values[tested_frame] = {'native': metrics(native_pred, y[tested_rows]), 'base': metrics(base_pred, y[tested_rows])}
                retain(facts, tested_rows, f'{name}:{source}:native', native_pred, y[tested_rows])
                retain(facts, tested_rows, f'{name}:{source}:base', base_pred, y[tested_rows])
            rho = values[target]['native']['rho']
            baseline = values[target]['base']['rho']
            gain = rho-baseline if rho is not None and baseline is not None else None
            units, support = matching(geometry, projection, train, layer, source)
            designs = {f'U{unit:05d}': product_design(base, projection, layer, unit) for unit in units}
            designs['base'] = base
            comparison = {key: spearman(predict_lofo(x, y, train, test), y[test]) for key, x in designs.items()}
            ordered = sorted(key for key, value in comparison.items() if value is not None)
            control = max(ordered, key=comparison.__getitem__) if ordered and len(units) == exact_n else None
            failure = []
            if control is None:
                failure.append('20 matched controls or a defined reference score unavailable')
            if rho is None or rho < rules['cross_frame_rho_min_each_direction']:
                failure.append('cross-frame rank correlation below calibration floor')
            if gain is None or gain < rules['delta_rho_vs_text_rms_min_each_direction']:
                failure.append('gain over text and RMS below calibration floor')
            scores[name][source] = {'target_frame': target, 'by_test_frame': values, 'cross_frame_delta_vs_base': gain,
                                     'matched_eligible_n': support, 'matched_units': units, 'control_scores': comparison,
                                     'chosen_control': control, 'failure': failure}
            fits[name][source] = {'native': model_for(native, y, train), 'base': model_for(base, y, train),
                                   'control_name': control, 'control': model_for(designs[control], y, train) if control else None}
        if all(not result['failure'] for result in scores[name].values()):
            passing.append(name)
    if passing:
        save(directory / 'frozen-program.json', {'gate_sha256': digest(GATES), 'per_layer_source_frame': fits,
             'discovery_genus_ids': families, 'passed_layers': passing,
             'weight_geometry': {key: digest(value.tolist()) for key, value in geometry.items()}})
    return {'gate_passed': bool(passing), 'passed_layers': passing, 'scores': scores,
            'failure': None if passing else 'neither layer passed both cross-frame directions and the control support gate'}


def bootstrap_difference(actual, native, control, draws):
    output = []
    matrix = np.stack((actual, native, control))
    for offset in range(0, len(draws), 500):
        ranks = rankdata(matrix[:, draws[offset:offset+500]], axis=-1)
        ranks -= ranks.mean(axis=-1, keepdims=True)
        denominators = np.linalg.norm(ranks[0], axis=-1) * np.linalg.norm(ranks[1:], axis=-1)
        if (denominators == 0).any():
            raise ValueError('undefined rank correlation in a paired bootstrap replicate')
        values = (ranks[0]*ranks[1:]).sum(axis=-1) / denominators
        output.extend(values[0]-values[1])
    return np.asarray(output)


def independent(facts, y, indices, families, geometry, projection, base, directory):
    source_program = read(directory / 'frozen-program.json')
    if (source_program['gate_sha256'] != digest(GATES) or not source_program['passed_layers']
            or set(families) & set(source_program['discovery_genus_ids'])
            or source_program['weight_geometry'] != {k: digest(v.tolist()) for k, v in geometry.items()}):
        raise ValueError('holdout attempted without a verified disjoint, same-weight calibration')
    rules = GATES['independent']
    rng = np.random.default_rng(rules['bootstrap_seed'])
    lengths = np.asarray([facts[i]['n_tokens'] for i in indices['museum']])
    draws = np.column_stack([rng.choice(group, (rules['bootstrap_iterations'], len(group)), replace=True)
                             for n in np.unique(lengths) if len(group := np.flatnonzero(lengths == n))])
    arrays, scores, passing = {}, {}, []
    for layer in LAYERS:
        name = f'B{layer}'
        native = product_design(base, projection, layer, TARGET_UNIT)
        scores[name] = {}
        for source, target in (FRAMES, FRAMES[::-1]):
            model = source_program['per_layer_source_frame'][name][source]
            designs = {'native': native, 'base': base}
            control = model['control_name']
            if control:
                designs['control'] = base if control == 'base' else product_design(base, projection, layer, int(control[1:]))
            predictions = {key: design @ np.asarray(model[key]['weights']) + model[key]['bias']
                           for key, design in designs.items()}
            values = {}
            for frame in FRAMES:
                rows = indices[frame]
                values[frame] = {key: metrics(pred[rows], y[rows]) for key, pred in predictions.items()}
                for key, pred in predictions.items():
                    retain(facts, rows, f'{name}:{source}:{key}', pred[rows], y[rows])
            cross, same = values[target], values[source]
            rho_cross, rho_same = cross['native']['rho'], same['native']['rho']
            rho_control = cross.get('control', {}).get('rho')
            cross_gain = rho_cross-rho_control if rho_cross is not None and rho_control is not None else None
            same_gain = rho_same-same['base']['rho'] if rho_same is not None and same['base']['rho'] is not None else None
            failures = []
            if name not in source_program['passed_layers']:
                failures.append('layer was not promoted by calibration; descriptive only')
            for label, value, threshold in (
                ('same-frame rho', rho_same, rules['same_frame_rho_min_each_direction']),
                ('same-frame gain over text and RMS', same_gain, rules['same_frame_delta_vs_text_rms_min_each_direction']),
                ('cross-frame rho', rho_cross, rules['cross_frame_rho_min_each_direction']),
                ('cross-frame gain over frozen control', cross_gain, rules['delta_rho_min_each_direction']),
            ):
                if value is None or value < threshold:
                    failures.append(label+' below frozen threshold')
            lower = None
            if control and cross_gain is not None:
                rows = indices[target]
                try:
                    samples = bootstrap_difference(y[rows], predictions['native'][rows], predictions['control'][rows], draws)
                    arrays[f'{name}_{source}_gain'] = samples
                    lower = float(np.quantile(samples, 1-rules['one_sided_confidence_per_primary_comparison']))
                except ValueError as err:
                    failures.append(str(err))
            if lower is None or lower <= 0:
                failures.append('paired simultaneous lower bound did not exceed zero')
            a, b = indices[source], indices[target]
            actual_delta = y[b]-y[a]
            predicted_delta = predictions['native'][b]-predictions['native'][a]
            scores[name][source] = {'target_frame': target, 'by_test_frame': values, 'control_name': control,
                                     'cross_frame_delta_vs_control': cross_gain, 'same_frame_delta_vs_base': same_gain,
                                     'paired_gain_lower': lower, 'paired_sentence_delta': metrics(predicted_delta, actual_delta),
                                     'failure': failures}
        if all(not result['failure'] for result in scores[name].values()):
            passing.append(name)
    if arrays:
        np.savez(directory / 'bootstrap.npz', **arrays)
    return {'gate_passed': bool(passing), 'passed_layers': passing, 'scores': scores,
            'failure': None if passing else 'neither frozen layer generalized by all prespecified independent gates'}


def score(directory, stage):
    facts, y, good, indices, families, geometry, projection, base = load_archive(directory, stage)
    distinct = {frame: len(np.unique(y[rows])) for frame, rows in indices.items()}
    if not good.all() or min(distinct.values()) < GATES['technical']['distinct_native_targets_min_per_frame']:
        result = {'gate_passed': False, 'passed_layers': [], 'failure': 'native G/U, exact BF16 product, or target variation gate failed'}
    elif stage == 'calibration':
        result = calibration(facts, y, indices, families, geometry, projection, base, directory)
    else:
        result = independent(facts, y, indices, families, geometry, projection, base, directory)
    result.update(n=len(families), n_questions=len(facts), native_gate_n=int(good.sum()), distinct_truth_by_frame=distinct)
    save(directory / 'case_results.json', facts)
    save(directory / 'conclusion.json', result)
    return result
