"""Score the frozen C022 rank validation only after both technical batches verify."""

import numpy as np

from c022_genus_frame_rank_audit import gap_floor, model_pred, order_pairs, silu
from c022_genus_frame_transfer_score import load_archive
from deploy.fleet_checker import spearman
from deploy.test_archive_client import save


def technical(directory, stage):
    facts, _, good, _, families, geometry, _, _ = load_archive(directory, stage, expected_genera=48)
    failed = [row['case_id'] for row, ok in zip(facts, good, strict=True) if not ok]
    return {'stage': stage, 'paired_genera': len(families), 'questions': len(facts), 'native_checks': int(good.sum()),
            'failed_cases': failed, 'technical_gate_passed': not failed, 'scientific_scores_computed': False}, geometry


def observations(directories):
    all_rows = {}
    geometry_reference = None
    for stage, directory in directories.items():
        facts, _, good, frames, genera, geometry, _, _ = load_archive(directory, stage, expected_genera=48)
        if not good.all():
            raise ValueError(f'{stage} failed native identity')
        if geometry_reference is None:
            geometry_reference = geometry
        elif (geometry.keys() != geometry_reference.keys() or
              any(not np.array_equal(value, geometry_reference[key]) for key, value in geometry.items())):
            raise ValueError('projection rows or native RMS normalization differ across batches')
        for j, genus in enumerate(genera):
            if genus in all_rows:
                raise ValueError('a genus appears in both acquisition batches')
            all_rows[genus] = {frame: facts[indices[j]] for frame, indices in frames.items()}
    return all_rows


def predictors(rows, models, genera):
    source = np.asarray([[*rows[i]['museum']['b39_gu'], rows[i]['museum']['native_truth']] for i in genera])
    g, u, _ = source.T
    endpoints = np.column_stack((g, u, silu(g), source[:, 2]))
    target = np.asarray([rows[i]['field']['native_truth'] for i in genera])
    early = {key: np.asarray([[rows[i]['field'][f'{layer}_projection'][key] - rows[i]['museum'][f'{layer}_projection'][key]
                               for layer in ('B28', 'B38')] for i in genera]) for key in ('g', 'u')}
    index = {genus: i for i, genus in enumerate(genera)}
    wrong_genus = models['pair_control_genus_permutation']
    if (len(wrong_genus) != len(genera) or set(wrong_genus.values()) != {genus.removeprefix('taxon-genus:') for genus in genera}):
        raise ValueError('the approved wrong-genus assignment is not a full permutation')
    wrong_index = [index['taxon-genus:'+wrong_genus[genus.removeprefix('taxon-genus:')]] for genus in genera]
    if any(i == j or rows[genera[i]]['museum']['n_tokens'] != rows[genera[j]]['museum']['n_tokens']
           for i, j in enumerate(wrong_index)):
        raise ValueError('wrong-genus control violates the frozen match')
    coefs = models['paired_early_shift_ridge']
    if len(coefs) != 2:
        raise ValueError('the two frozen G/U regressions are required')
    delta = np.column_stack([early[m] @ np.asarray(coef['weights_B28_B38']) + coef['bias']
                             for m, coef in zip(('g', 'u'), coefs, strict=True)])
    affine = models['positive_product_affine']
    if affine['slope'] < 0:
        raise ValueError('output control must be order preserving')
    predictions = {'A': affine['slope']*source[:, 2]+affine['intercept'],
                   'B': model_pred(endpoints, *models['common_GU_shift']),
                   'C': model_pred(endpoints, *delta.T),
                   'D': model_pred(endpoints, *delta[wrong_index].T)}
    if not np.isfinite(target).all() or any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('non-finite frozen prediction or native target')
    return endpoints, target, early, predictions, delta, wrong_index


def bootstrap_measures(errors, native_inverse, native_robust, pairs, lengths, rules):
    rng = np.random.default_rng(rules['seed'])
    n_draws = rules['draws']
    counts = np.zeros((n_draws, len(lengths)), dtype=np.int32)
    for size in np.unique(lengths):
        group = np.flatnonzero(lengths == size)
        counts[:, group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), n_draws)
    i, j = pairs
    rates = np.full(n_draws, np.nan)
    for first in range(0, n_draws, 250):
        last = min(first+250, n_draws)
        per_genus = counts[first:last]
        weight = per_genus[:, i]*per_genus[:, j]
        den = weight[:, native_robust].sum(axis=1)
        num = weight[:, native_robust & native_inverse].sum(axis=1)
        rates[first:last] = np.divide(num, den, where=den != 0, out=np.full(len(den), np.nan))
    gain = {key: counts @ (errors[key]-errors['C'])/len(lengths) for key in ('A', 'B', 'D')}
    return rates, gain


def score(directory, rows, models, gates):
    genera = sorted(rows)
    if len(genera) != gates['technical']['paired_genera']:
        raise ValueError('both frozen batches are required for scoring')
    distinct = {frame: len({row[frame]['native_truth'] for row in rows.values()}) for frame in ('museum', 'field')}
    if min(distinct.values()) < gates['technical']['minimum_distinct_targets_per_frame']:
        raise ValueError('per-frame number of distinct native outputs is below the frozen technical floor')
    source, target, early, pred, delta, wrong = predictors(rows, models, genera)
    errors = {key: np.abs(p-target) for key, p in pred.items()}
    pairs = np.triu_indices(len(genera), 1)
    i, j = pairs
    museum_gap, field_gap, inverse, comparable, robust = order_pairs(source[:, 3], target, pairs)
    n_robust = int(robust.sum())
    n_inverse = int((robust & inverse).sum())
    rate = n_inverse / n_robust if n_robust else None
    lengths = np.asarray([rows[name]['museum']['n_tokens'] for name in genera])
    rank_rules = gates['rank']
    samples, gains = bootstrap_measures(errors, inverse, robust, pairs, lengths, rank_rules['bootstrap'])
    valid = np.isfinite(samples)
    lower, upper = np.quantile(samples, [.05, .95]).tolist() if valid.all() else (None, None)
    strong = rank_rules['stable_reversal']
    preserved = rank_rules['mostly_preserved']
    stable = rate is not None and lower is not None and rate >= strong['rate_floor'] and lower > strong['lower_one_sided_95_ci_above']
    retained = rate is not None and upper is not None and rate <= preserved['rate_ceiling'] and upper < preserved['upper_one_sided_95_ci_below']
    rank = {'strict_comparable': int(comparable.sum()), 'strict_inverse': int(inverse.sum()),
            'robust_comparable': n_robust, 'robust_inverse': n_inverse, 'robust_rate': rate,
            'one_sided95_lower': lower, 'one_sided95_upper': upper, 'undefined_bootstrap_draws': int((~valid).sum()),
            'classification': 'stable_reversal' if stable else 'mostly_preserved' if retained else 'inconclusive'}
    by_arm, predicted_inverse, predicted_gap = {}, {}, {}
    for key, p in pred.items():
        gaps = p[i]-p[j]
        secure = np.abs(gaps) > gap_floor(p[i])+gap_floor(p[j])
        flip = robust & secure & (np.sign(gaps) != np.sign(museum_gap))
        tp = int((flip & inverse).sum())
        total = int(flip.sum())
        predicted_inverse[key], predicted_gap[key] = flip, gaps
        by_arm[key] = {'mae': float(errors[key].mean()), 'rho': spearman(p, target), 'robust_inversions_predicted': total,
                       'robust_inversions_hit': tp, 'precision': tp/total if total else None,
                       'recall': tp/n_inverse if n_inverse else None}
    spec = gates['specificity']
    ablations, failure = {}, []
    for control in ('A', 'B', 'D'):
        reduction = (by_arm[control]['mae']-by_arm['C']['mae'])/by_arm[control]['mae'] if by_arm[control]['mae'] > 0 else None
        lo = float(np.quantile(gains[control], 1-spec['one_sided_simultaneous_lower_ci_each']))
        ablations[control] = {'relative_mae_reduction_C': reduction, 'paired_simultaneous_lower_bound': lo}
        if reduction is None or reduction < spec['mae_reduction_min_relative_each_vs_A_B_D']:
            failure.append(f'C versus {control}: relative MAE gain below frozen floor')
        if lo <= 0:
            failure.append(f'C versus {control}: paired simultaneous lower bound not positive')
    for key in ('precision', 'recall'):
        value = by_arm['C'][key]
        if value is None or value < spec['robust_inversion_'+key+'_min']:
            failure.append(f'C: robust reversal {key} below frozen floor or undefined')
    score_rows = []
    for n, genus in enumerate(genera):
        score_rows.append({'family_id': genus, 'frames': rows[genus], 'wrong_genus': genera[wrong[n]],
                           'early_museum_to_field_g_u': {key: arr[n].tolist() for key, arr in early.items()},
                           'predicted_native_gu_delta_C': delta[n].tolist(), 'native_field_product': float(target[n]),
                           'predictions': {key: float(array[n]) for key, array in pred.items()},
                           'absolute_errors': {key: float(array[n]) for key, array in errors.items()}})
    flips = []
    for n, (a, b) in enumerate(zip(i, j, strict=True)):
        if not inverse[n] and not any(mask[n] for mask in predicted_inverse.values()):
            continue
        flips.append({'genus_a': genera[a], 'genus_b': genera[b], 'museum_gap': float(museum_gap[n]), 'field_gap': float(field_gap[n]),
                      'native_inverse': bool(inverse[n]), 'robust_both_native_gaps': bool(robust[n]),
                      'predicted_field_gaps': {key: float(arr[n]) for key, arr in predicted_gap.items()},
                      'robust_inverse_predictions': {key: bool(arr[n]) for key, arr in predicted_inverse.items()}})
    save(directory / 'case_results.json', score_rows)
    save(directory / 'rank-reversals.json', flips)
    np.savez(directory / 'bootstrap.npz', reversal_rate=samples, **{f'paired_gain_C_vs_{key}': arr for key, arr in gains.items()})
    result = {'n_genera': len(genera), 'n_questions': 2*len(genera), 'target_distinct_by_frame': distinct,
              'rank_gate': rank, 'predictions': by_arm, 'specificity_comparisons': ablations,
              'specificity_passed': not failure, 'specificity_failures': failure,
              'full_hypothesis_passed': stable and not failure, 'new_gpu_forwards_in_scoring': 0,
              'scope': 'museum to field; measured museum B39 start and both early states; no causal intervention'}
    save(directory / 'conclusion.json', result)
    return result
