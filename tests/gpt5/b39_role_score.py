"""Score frozen U16269 captures on CPU using family-clustered bounds."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import b39_role_panel as panel

NATURAL_K = 19  # 15 natural differences, 2 role contrasts, 2 non-role predictors.
CAUSAL_K = 12   # 6 edited comparisons, 5 KL endpoints, 1 gold-margin recovery.
CONTROLS = ('rotation', 'matched_unit')
RECOVERY = ('predicted', 'grid_truth', 'constant', 'lexical', 'shuffled')


def vocab(logits, ids):
    original = np.asarray(logits, dtype=np.float64)
    return {color: float(np.logaddexp.reduce(original[terms])) for color, terms in ids.items()}


def kl(clean, branch):
    p, q = np.asarray(clean, dtype=np.float64), np.asarray(branch, dtype=np.float64)
    p, q = p - np.logaddexp.reduce(p), q - np.logaddexp.reduce(q)
    return max(0., float(np.dot(np.exp(p), p-q)))


def gold_margin(words, gold):
    return words[gold] - max(value for color, value in words.items() if color != gold)


def sample_draws(families):
    groups = defaultdict(list)
    for i, (name, stratum) in enumerate(families):
        groups[stratum].append(i)
    rng = np.random.default_rng(1626902)
    return np.concatenate([rng.choice(group, size=(80000, len(group))) for group in groups.values()], axis=1)


def bounds(values, k):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError('undefined uncertainty estimate')
    return np.quantile(a, [.025/k, 1-.025/k]).tolist()


def in_region(value, limits):
    lo, hi = limits
    return np.isfinite(value) and (lo is None or value >= lo) and (hi is None or value <= hi)


def interval_status(interval, limits):
    lo, hi = limits
    if in_region(interval[0], limits) and in_region(interval[1], limits):
        return 'supported'
    if (lo is not None and interval[1] < lo) or (hi is not None and interval[0] > hi):
        return 'opposite_or_outside_effect'
    return 'uncertain'


def check_pairs(matrix, draws, limits, k):
    valid = np.isfinite(matrix).all(axis=1)
    n = int(valid.sum())
    frame_hits = [sum(in_region(v, limits) for v in col) for col in matrix.T]
    joint_hits = sum(all(in_region(v, limits) for v in pair) for pair in matrix)
    if n < 48:
        return dict(passed=False, status='insufficient_pairs', paired=n, joint_hits=joint_hits,
                    frame_hits=frame_hits, limits=limits)
    family_means = np.where(valid, matrix.mean(1), np.nan)
    ci = bounds(np.nanmean(family_means[draws], axis=1), k)
    state = interval_status(ci, limits)
    return dict(passed=(state == 'supported' and joint_hits >= 48 and min(frame_hits) >= 48),
                status=state, paired=n, joint_hits=joint_hits, frame_hits=frame_hits,
                limits=limits, mean=float(np.nanmean(family_means)), ci=ci)


def differences(table, pairs):
    return {role: table[plus] - table[minus] for role, (minus, plus) in pairs.items()}


def read_captures(work, name, freeze_sha, split, rows, ids):
    """Read only a completed stage whose chunks and input identity were committed."""
    work = Path(work)
    complete_path = work/f'{name}-done.json'
    complete = panel.read(complete_path)
    if (complete['freeze_sha256'] != freeze_sha or complete['split'] != split
            or complete['stage'] != name):
        raise ValueError('capture belongs to a different frozen stage')
    indexed = {row['case_id']: row for row in rows}
    output = {}
    for chunk in complete['chunks']:
        stem = f'{name}-{chunk["index"]:04d}'
        scores, records = work/(stem+'.npz'), work/(stem+'.json')
        if panel.file_sha(scores) != chunk['scores'] or panel.file_sha(records) != chunk['records']:
            raise ValueError('capture checksum mismatch')
        descriptors = panel.read(records)
        with np.load(scores, allow_pickle=False) as field:
            for i, rec in enumerate(descriptors):
                key = rec['case_id']
                if key in output or rec['input_sha256'] != indexed[key]['input_sha256']:
                    raise ValueError('duplicate or mismatched input')
                original = field['logits_clean'][i]
                if name == 'native':
                    clean_words = vocab(original, ids)
                    zero = field['logits_zero'][i]
                    clean_residual = field['residual_clean'][i]
                    delta = field['residual_zero'][i].astype(float)-clean_residual
                    dose = float(np.linalg.norm(delta))
                    rec['exact_zero'] = not np.any(delta)
                    rec['restored'] = (clean_residual.tobytes() == field['residual_restored'][i].tobytes()
                                       and original.tobytes() == field['logits_restored'][i].tobytes())
                    rec['sham'] = (clean_residual.tobytes() == field['residual_sham'][i].tobytes()
                                  and original.tobytes() == field['logits_sham'][i].tobytes())
                    rec['effects'] = {}
                    for control in CONTROLS:
                        control_delta = field['residual_'+control][i].astype(float)-clean_residual
                        control_dose = float(np.linalg.norm(control_delta))
                        cosine = float(np.dot(delta, control_delta)/(dose*control_dose)) if dose*control_dose else None
                        ctrl = vocab(field['logits_'+control][i], ids)
                        zero_words = vocab(zero, ids)
                        eligible = rec['restored'] and rec['sham'] and (
                            rec['exact_zero'] or (dose >= .01 and abs(control_dose-dose)/dose <= .05
                                                  and (control != 'rotation' or
                                                       (cosine is not None and abs(cosine) <= .10))
                                                  and rec['selected'][control] is not None))
                        effect = (ctrl['蓝']-ctrl['黄']) - (zero_words['蓝']-zero_words['黄'])
                        rec['effects'][control] = dict(dose=dose, control_dose=control_dose,
                                                       cosine=cosine, value=0. if rec['exact_zero'] else effect,
                                                       eligible=eligible)
                    rec['kl'] = {arm: kl(original, field['logits_'+arm][i]) for arm in ('zero', *RECOVERY)}
                    margin = gold_margin(clean_words, indexed[key]['gold'])
                    removed = gold_margin(vocab(zero, ids), indexed[key]['gold'])
                    restored = gold_margin(vocab(field['logits_predicted'][i], ids), indexed[key]['gold'])
                    rec['margin_recovery'] = abs(margin-removed)-abs(margin-restored)
                    rec['dose_half'] = float(np.linalg.norm(field['residual_half'][i].astype(float)-clean_residual))
                    rec['max_logits_change'] = float(np.abs(original-zero).max())
                    rec['first_tokens'] = {arm[7:]: int(field[arm][i].argmax()) for arm in field.files
                                           if arm.startswith('logits_')}
                else:
                    words = vocab(original, ids)
                    rec['M'] = words['蓝'] - words['黄']
                    rec['margin'] = gold_margin(words, indexed[key]['gold'])
                    rec['correct'] = bool(rec['ended'] and rec['answer'].strip() in
                                          (indexed[key]['gold'], indexed[key]['gold']+'色'))
                    rec['first_token'] = int(original.argmax())
                output[key] = rec
    if set(output) != set(indexed):
        raise ValueError('incomplete capture or unexpected case')
    return output, panel.file_sha(complete_path)


def array(rows, records, field):
    families = sorted({row['family'] for row in rows})
    frames = sorted({row['frame'] for row in rows})
    return {case: np.asarray([[records[f'{family}-{frame}-{case}'][field] for frame in frames]
                              for family in families])
            for case in panel.CASES}


def natural_score(rows, records, draws):
    answer = array(rows, records, 'correct')
    margin = array(rows, records, 'margin')
    behavior = {case: {'correct': correct.sum(0).tolist(),
                       'margin': (margin[case] >= .5).sum(0).tolist(),
                       'passed': bool(min(correct.sum(0)) >= 52 and min((margin[case] >= .5).sum(0)) >= 48)}
                for case, correct in answer.items()}
    fields = {field: differences(array(rows, records, field), panel.PAIRS) for field in ('G', 'H', 'U', 'A', 'M')}
    results = {f'{role}:{field}': check_pairs(fields[field][role], draws, limits, NATURAL_K)
               for role, fieldspec in panel.NATURAL.items() for field, limits in fieldspec.items()}
    results['T-N:G'] = check_pairs(fields['G']['T']-fields['G']['N'], draws, (.5, None), NATURAL_K)
    results['C-N:U'] = check_pairs(fields['U']['C']-fields['U']['N'], draws, (.25, None), NATURAL_K)
    h, u, a = (array(rows, records, field) for field in ('H', 'U', 'A'))
    hd, ud = fields['H']['T'], fields['U']['T']
    arms = np.maximum(np.abs(hd*u['T-']), np.abs(h['T-']*ud))
    eligible = (arms >= 1.).all(axis=1)
    ratios = np.abs(fields['A']['T'][eligible]) / arms[eligible]
    properties = {'T_cancellation_eligible': int(eligible.sum()),
                  'T_cancellation_ratio_median': float(np.median(ratios)) if ratios.size else None}
    predictors = {}
    for field in ('G', 'U', 'A'):
        raw = np.asarray([records[row['case_id']][field] for row in rows])
        estimate = np.asarray([records[row['case_id']]['forecast'][field] for row in rows])
        rho = spearmanr(raw, estimate).statistic if np.ptp(raw) and np.ptp(estimate) else np.nan
        predictors[field] = dict(mae=float(np.mean(np.abs(raw-estimate))),
                                 rho=float(rho) if np.isfinite(rho) else None)
    for rec in records.values():
        rec['abs_fit_a'] = abs(rec['A']-rec['forecast']['A'])
        for base in ('constant', 'lexical', 'role_a'):
            rec['abs_'+base] = abs(rec['A']-rec['forecast'][base])
    fit = np.mean(list(array(rows, records, 'abs_fit_a').values()), axis=0)
    predictive_passes = []
    for base in ('constant', 'lexical', 'role_a'):
        ref = np.mean(list(array(rows, records, 'abs_'+base).values()), axis=0)
        a, b = fit.mean(1), ref.mean(1)
        means = b[draws].mean(1)
        gain = 1.-a[draws].mean(1)/np.maximum(means, 1e-12)
        ci = bounds(gain, NATURAL_K)
        frame_gain = 1.-fit.mean(0)/np.maximum(ref.mean(0), 1e-12)
        passed = bool(ci[0] > 0 and 1.-a.mean()/max(b.mean(), 1e-12) >= .20 and min(frame_gain) > 0)
        predictors[base] = dict(mae=float(ref.mean()), point_gain=float(1.-a.mean()/max(b.mean(), 1e-12)),
                                frame_gains=frame_gain.tolist(), gain_ci=ci, passed=passed)
        if base != 'role_a':
            predictive_passes.append(passed)
    passed = all(item['passed'] for item in behavior.values()) and all(
        item['passed'] for item in results.values()) and all(predictive_passes)
    return dict(passed=passed, behavior=behavior, natural=results, predictor=predictors, diagnostics=properties)


def causal_score(rows, records, draws):
    results = {}
    for control in CONTROLS:
        for rec in records.values():
            detail = rec['effects'][control]
            rec['matched_effect'] = detail['value'] if detail['eligible'] else np.nan
            rec['nonzero'] = not rec['exact_zero']
            rec['matched'] = detail['eligible']
        effects = array(rows, records, 'matched_effect')
        nonzero = array(rows, records, 'nonzero')
        matched = array(rows, records, 'matched')
        for role, (minus, plus) in panel.PAIRS.items():
            # A family is eligible at all nonzero positions in the role comparison.
            need = nonzero[minus] | nonzero[plus]
            total = int(need.any(1).sum())
            valid = ((matched[minus] | ~nonzero[minus]) & (matched[plus] | ~nonzero[plus])).all(1)
            coverage = int((valid & need.any(1)).sum())
            outcome = check_pairs(effects[plus]-effects[minus], draws, panel.EFFECT[role], CAUSAL_K)
            outcome.update(in_scope_nonzero=total, matched_nonzero=coverage)
            outcome['passed'] &= bool((not total or coverage/total >= .90)
                                      and (role != 'T' or coverage >= 48))
            results[f'{control}:{role}'] = outcome

    technical = array(rows, {i: {'valid': v['restored'] and v['sham']} for i, v in records.items()}, 'valid')
    all_exact = all(rec['restored'] and rec['sham'] for rec in records.values())
    eligible = technical['T+'].all(1) & technical['T-'].all(1)
    k_vectors = {}
    for arm in ('zero', *RECOVERY):
        c = array(rows, {i: {'value': v['kl'][arm]} for i, v in records.items()}, 'value')
        k_vectors[arm] = np.where(eligible, (c['T+']+c['T-']).mean(1)/2, np.nan)
    c = array(rows, records, 'margin_recovery')
    diagnostic = dict(technical_families=int(eligible.sum()), all_exact=all_exact,
                      dose_half_le_zero=sum(rec['dose_half'] <= rec['effects']['rotation']['dose']
                                            for rec in records.values()),
                      non_target_generation_changes={
                          arm: sum(rec.get('generations', {}).get(arm) != rec.get('generations', {}).get('clean')
                                   for rec in records.values() if rec.get('generations') and
                                   rec['case'] in ('C+', 'CN-', 'N+'))
                          for arm in ('zero', 'predicted')})
    if eligible.sum() < 48:
        return dict(passed=False, effects=results, recovery={'status': 'insufficient_pairs'}, diagnostics=diagnostic)
    metrics = {arm: np.nanmean(x[draws], axis=1) for arm, x in k_vectors.items()}
    safe = np.maximum(metrics['zero'], 1e-15)
    r, oracle = 1.-metrics['predicted']/safe, 1.-metrics['grid_truth']/safe
    score_inputs = {
        'ablation_KL': (metrics['zero'], (1e-5, None)),
        'grid_recovery': (oracle, (.20, None)),
        'predicted_recovery': (r, (.40, None)),
        'half_grid': (r-.5*oracle, (0., None)),
        'improvement_over_nonrole': (
            (np.minimum(metrics['constant'], metrics['lexical'])-metrics['predicted'])/safe, (0., None)),
        'move_gold_margin_towards_clean': (
            np.nanmean(np.where(eligible, (c['T+']+c['T-']).mean(1)/2, np.nan)[draws], axis=1), (0., None)),
    }
    recovery = {}
    for key, (values, limits) in score_inputs.items():
        ci = bounds(values, CAUSAL_K)
        status = interval_status(ci, limits)
        strict = key in ('improvement_over_nonrole', 'move_gold_margin_towards_clean')
        recovery[key] = dict(ci=ci, limits=limits, status=status,
                             passed=status == 'supported' and (not strict or ci[0] > 0))
    recovery['by_arm_mean_KL'] = {k: float(np.nanmean(v)) for k, v in k_vectors.items()}
    recovery['gain_over_within_role_shuffle_ci'] = bounds((metrics['shuffled']-metrics['predicted'])/safe, CAUSAL_K)
    passed = all_exact and all(i['passed'] for i in results.values()) and all(
        recovery[key]['passed'] for key in score_inputs)
    return dict(passed=passed, effects=results, recovery=recovery, diagnostics=diagnostic)


def score(directory, split, stage, release):
    rows = panel.panel_for_read(directory, split, release)
    marker = panel.verified_manifest(directory)
    freeze_sha = panel.file_sha(directory/'freeze.json')
    work = directory/f'{split}-run'
    target = work/('natural-score.json' if stage == 'natural' else 'conclusion.json')
    if target.exists():
        raise FileExistsError('this frozen decision already has a score')
    families = sorted({(r['family'], r['stratum']) for r in rows})
    draws = sample_draws(families)
    natural, digest = read_captures(work, 'natural', freeze_sha, split, rows, marker['answers'])
    report = dict(schema='b39_role_score.v1', split=split, freeze_sha256=freeze_sha,
                  natural_sha256=digest, natural=natural_score(rows, natural, draws), all_passed=False)
    if stage == 'final':
        if not report['natural']['passed']:
            raise ValueError('natural gate failed; stop this frozen stage')
        native, intervention_digest = read_captures(work, 'native', freeze_sha, split, rows, marker['answers'])
        report['native_sha256'] = intervention_digest
        report['causal'] = causal_score(rows, native, draws)
        report['all_passed'] = report['causal']['passed']
    panel.atomic(target, panel.canonical(report))
    print(panel.canonical({'split': split, 'stage': stage, 'natural_passed': report['natural']['passed'],
                           'all_passed': report['all_passed']}).decode().strip())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('natural', 'final'))
    cli.add_argument('--split', choices=panel.SPLITS, default='confirm')
    cli.add_argument('--directory', type=Path, default=panel.OUT)
    cli.add_argument('--release', type=Path)
    args = cli.parse_args()
    score(args.directory, args.split, args.stage, args.release)
