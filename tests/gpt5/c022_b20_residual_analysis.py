"""Analyze existing BF16 fields without running the model or reading a lockbox."""

from collections import Counter
from itertools import combinations

import numpy as np

from c022_b20_residual_preflight import METHOD, OUTPUT, RAW, RUN
from deploy.fleet_checker import _ranks, spearman
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha


METHODS = ('direction', 'coordinate_1', 'coordinates_8')
SEED = METHOD['seed']
PERMUTATIONS = 999
PROJECTIONS = 20
CONTROL = 'text_rms'


def bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def standardize(train, test):
    mean = train.mean(axis=0)
    stdev = train.std(axis=0)
    scale = np.where(stdev > 1e-12, stdev, 1.)
    return (train - mean) / scale, (test - mean) / scale


def regression_maps(train, test):
    x, a = standardize(train, test)
    inverse = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T)
    return x @ inverse + 1 / len(x), a @ inverse + 1 / len(x)


def normalized_kept_coordinates(x, y, x_test, selected):
    train = x.T[selected].transpose(0, 2, 1)
    test = x_test[selected]
    kernel = train.transpose(0, 2, 1) @ train + np.eye(selected.shape[1])
    weights = np.linalg.solve(kernel, (train.transpose(0, 2, 1) @ y.T[..., None]))[..., 0]
    return np.einsum('ij,ij->i', test, weights)


def fit_fold(residual, unit, nuisance, compact, truth, train, index, random_directions):
    hat, extrapolate = regression_maps(nuisance[train], nuisance[index])
    nx = unit[train]
    target = truth[train]
    remain = target - hat @ target
    context = nx - hat @ nx
    single = unit[index] - extrapolate @ nx
    original = regression_maps(compact[train], compact[index])[1] @ target
    simple = extrapolate @ target
    center = residual[train].mean(axis=0)
    contrast = np.sqrt(np.mean(np.square(residual - center), axis=1))
    radial = np.column_stack((nuisance, contrast))
    radius = regression_maps(radial[train], radial[index])[1] @ target

    average = float(np.mean(np.sum(context * context, axis=1)))
    if average <= 1e-16:
        raise ValueError('residual direction degenerates after text/RMS adjustment')
    kernel = context @ context.T / average
    dual = np.linalg.solve(kernel + np.eye(len(context)), remain)
    directional = simple + (single @ context.T / average) @ dual
    signed_direction = context.T @ dual[:, 0] / average

    x, single_z = standardize(context, single)
    association = x.T @ remain
    selected = np.argsort(-np.abs(association), axis=0, kind='stable')[:8].T
    one = simple + normalized_kept_coordinates(x, remain, single_z, selected[:, :1])
    eight = simple + normalized_kept_coordinates(x, remain, single_z, selected)
    # Equal-output-budget controls use fixed directions selected independently of the target.
    z, probe = standardize(context @ random_directions, single @ random_directions)
    random = simple[0] + probe * (z.T @ remain[:, 0]) / (np.sum(z*z, axis=0) + 1)
    values = {'length_rms': original, CONTROL: simple, 'centered_rms': radius, 'direction': directional,
              'coordinate_1': one, 'coordinates_8': eight}
    return values, selected[0], np.sign(association[selected[0], 0]), signed_direction, random


def metrics(predictions, truth):
    return {'spearman': spearman(predictions, truth),
            'mae': float(np.mean(np.abs(np.asarray(predictions) - truth)))}


def nearest_sign_flip(rms, compact, cases, true):
    pairs = [(abs(rms[a]-rms[b]), -abs(true[a]-true[b]), a, b)
             for a, b in combinations(range(len(cases)), 2)
             if true[a]*true[b] < 0 and compact[a, 0] == compact[b, 0]]
    if not pairs:
        return None
    difference, _, a, b = sorted(pairs)[0]
    return {'rms_difference': difference, 'token_length': int(compact[a, 0]),
            'cases': [{'id': cases[i]['case_id'], 'rms': rms[i], 'b39_native': true[i]} for i in (a, b)]}


def main():
    permit = read(OUTPUT / 'registration.json')
    plan = read(OUTPUT / 'protocol.json')
    selection = plan['analysis']['selection']
    if (permit['id'] != RUN or permit['state'] != 'running' or permit['decision'] != 'analysis_only'
            or permit['plan_sha'] != digest(plan) or plan['analysis']['scoring_sha256'] != digest(METHOD)
            or file_sha(__file__) != plan['analysis']['code_sha256']
            or any(file_sha(RAW / name) != sha for name, sha in selection['source_artifacts_sha256'].items())):
        raise ValueError('original-field analysis requires the registered freeze and verified files')
    cases = read(RAW / 'case_results.json')
    order = read(RAW / 'questions.json')
    assert len({r['family_id'] for r in cases}) == len(cases) == 20
    assert [r['item_id'] for r in order] == [r['case_id'] for r in cases]
    fields = []
    targets = []
    for k in range(3):
        with np.load(RAW / f'native-batch-{k}.npz', allow_pickle=False) as z:
            fields.append(bf16(z['b20_last_residual_bf16']))
            targets.append(bf16(z['b39_activation_bf16'][:, 5605]))
    residual = np.concatenate(fields)
    y = np.concatenate(targets)
    assert residual.shape == (20, 5120) and np.array_equal(y, [row['truth'] for row in cases])
    assert np.isfinite(residual).all() and np.isfinite(y).all()
    radius = np.linalg.norm(residual, axis=1)
    unit = residual / radius[:, None]
    rms = np.array([row['features']['b20_last_input_rms'] for row in cases])
    assert np.allclose(radius / np.sqrt(residual.shape[1]), rms, rtol=2e-6, atol=2e-7)
    raw_text = np.asarray([row['text_features'] for row in cases], dtype=np.float64)
    compact = np.column_stack((raw_text[:, 0], rms))
    nuisance = np.column_stack((raw_text, rms))
    rng = np.random.default_rng(SEED)
    permuted = np.column_stack([y, *(rng.permutation(y) for _ in range(PERMUTATIONS))])
    random = rng.standard_normal((residual.shape[1], PROJECTIONS))
    random /= np.linalg.norm(random, axis=0)
    all_predictions = {key: np.empty_like(permuted) for key in ('length_rms', CONTROL, 'centered_rms', *METHODS)}
    random_predictions = np.empty((len(y), PROJECTIONS))
    folds = []
    directions = []
    for i, case in enumerate(cases):
        train = np.arange(len(y)) != i
        values, coordinates, signs, direction, rand = fit_fold(residual, unit, nuisance, compact, permuted, train, i, random)
        for name, prediction in values.items():
            all_predictions[name][i] = prediction
        random_predictions[i] = rand
        directions.append(direction)
        folds.append({'case_id': case['case_id'], 'family_id': case['family_id'], 'native_truth': y[i],
                      'input_rms': rms[i], 'selected_coordinates': coordinates.tolist(), 'coordinate_signs': signs.tolist(),
                      'predictions': {name: float(value[0]) for name, value in values.items()}})
        print(f'CPU leave-one-genus-out {i+1}/{len(y)}', flush=True)

    scores = {name: metrics(v[:, 0], y) for name, v in all_predictions.items()}
    original = read(RAW / 'conclusion.json')
    assert abs(scores['length_rms']['spearman'] - original['score']) < 1e-12
    observed_gain = max(scores[name]['spearman'] - scores[CONTROL]['spearman'] for name in METHODS)
    null_gain = []
    for i in range(1, permuted.shape[1]):
        control = spearman(all_predictions[CONTROL][:, i], permuted[:, i])
        null_gain.append(max(spearman(all_predictions[name][:, i], permuted[:, i]) - control for name in METHODS))
    random_scores = [spearman(random_predictions[:, j], y) for j in range(PROJECTIONS)]
    counts = Counter(j for fold in folds for j in fold['selected_coordinates'])
    sign_counts = {j: Counter(int(fold['coordinate_signs'][fold['selected_coordinates'].index(j)])
                              for fold in folds if j in fold['selected_coordinates']) for j, _ in counts.most_common(16)}
    stable = [{'coordinate': j, 'fold_count': counts[j], 'positive_sign': sign_counts[j][1],
               'negative_sign': sign_counts[j][-1]} for j in sign_counts]
    v = np.asarray(directions)
    v /= np.linalg.norm(v, axis=1)[:, None]
    similarities = (v @ v.T)[np.triu_indices(len(v), 1)]
    r_truth = _ranks(y.tolist())
    for method in all_predictions:
        rank = _ranks(all_predictions[method][:, 0].tolist())
        for i, fold in enumerate(folds):
            fold.setdefault('absolute_rank_errors', {})[method] = abs(r_truth[i] - rank[i])
    result = {'methods': scores, 'original_best_matched_b39': max(original['baselines'].values()),
              'n': len(y), 'native_dims': residual.shape[1], 'new_model_forwards': 0,
              'rms_range': [float(rms.min()), float(rms.max())], 'rms_cv': float(rms.std()/rms.mean()),
              'rms_vs_target': metrics(rms, y)['spearman'], 'nearest_same_length_sign_flip': nearest_sign_flip(rms, compact, cases, y),
              'mean_direction_energy_fraction': float(np.mean(np.square(unit @ (unit.mean(0) / np.linalg.norm(unit.mean(0)))))),
              'fold_direction_median_cosine': float(np.median(similarities)), 'coordinate_stability': stable,
              'random_projections': random_scores,
              'random_projection_best': max(random_scores),
              'permutation_screen': {'n': len(null_gain), 'observed_best_gain_vs_text_rms': observed_gain,
                                     'max_method_gain_null_95': float(np.quantile(null_gain, .95)),
                                     'nominal_tail_fraction': float((1+np.sum(np.asarray(null_gain) >= observed_gain))/(len(null_gain)+1)),
                                     'scope': 'global label shuffle controls selection only; exploratory on these 20 families'},
              'source_run_id': selection['source_run_id'], 'source_receipt_sha256': selection['source_receipt_sha256'],
              'evidence_scope': 'exploratory discovery reanalysis; no causal or independent evidence'}
    save(OUTPUT / 'conclusion.json', result)
    save(OUTPUT / 'case_results.json', folds)
    np.savez(OUTPUT / 'diagnostics.npz', direction=v, null_gain=np.asarray(null_gain), rand=random_predictions)
    print({key: value['spearman'] for key, value in scores.items()}, flush=True)
    print('Exploratory comparison complete. New model forwards: zero.', flush=True)


if __name__ == '__main__':
    main()
