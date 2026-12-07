"""Audit layer and G/U prediction contributions in the verified C022 paired panel."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
from time import monotonic
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np

from c022_genus_frame_rank_audit import RUN as TRAIN_RUN, assert_sealed, gap_floor, model_pred, order_pairs, silu, terms
from c022_genus_rank_validation_score import observations, predictors
from c022_lockbox_native import ridge
from deploy.fleet_checker import spearman
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_genus_frame_transfer import readback
from run_c022_genus_rank_validation import EXECUTION, RUN_PREFIX, approved, active_code, verified_batch
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from verify_c022_center_online import CENTER, TOKEN_FILE, Center


RUN = 'c022-genus-layer-contribution-v1'
OUT = EXECUTION.parents[2] / 'c022_genus_layer_contribution_v1'
PARENT = RUN_PREFIX + 'score'
PARENT_SHA = 'beff698f951836f63362f5c4753eedf6f88e78d7592beb7249c8c06802bb837a'
TRAIN_SHA = '249aa3c0f38ac95fc6cc4e77d01d5428d8c760c90666906b022132068cf70ede'
METHOD = {
    'scope': 'archive reuse; 40 old genera for all fitting; no refit on the now observed 96; post-hoc descriptive mechanism diagnostics',
    'variants': ['frozen A/B/C/D', 'alpha=1 single-layer refits with same training and response',
                 'same-budget product-delta-only controls and raw G/U projection-delta transport',
                 'cross all four G sources and U sources (common, B28, B38, both)',
                 'paired average of marginal G/U improvements over common G/U; paired whole-genus intervals'],
    'misses': 'preserve all originally missed robust reversals; separate sign from effective BF16 gap; substitute true G/U oracles and exact finite-difference error terms',
    'bootstrap': {'seed': 3601, 'draws': 30000, 'stratification': 'input length', 'unit': 'genus'},
    'new_model_forwards': 0,
}
ROLES = {'questions.json': 'questions', 'protocol.json': 'protocol', 'case_results.json': 'case_results',
         'conclusion.json': 'results', 'missed_pairs.json': 'derived', 'variant-predictions.npz': 'derived',
         'scoring.log': 'log', 'source-verification.json': 'reproducibility', 'fit-coefficients.json': 'reproducibility',
         'center-query.json': 'reproducibility', 'preflight.json': 'reproducibility', 'registration.json': 'reproducibility'}


def checked_receipt(archive, run_id, receipt_sha, directory, names):
    receipt = archive.request('/runs/' + run_id + '/receipt?verify=true')
    if (receipt['receipt_sha256'] != receipt_sha or not receipt['readback_verified']
            or receipt['archive_state'] != 'server_verified'):
        raise ValueError(f'parent receipt verification failed: {run_id}')
    hashes = {row['name']: row['sha256'] for row in receipt['artifacts'] if row['availability'] == 'uploaded'}
    if any(file_sha(directory / name) != hashes[name] for name in names):
        raise ValueError(f'parent files differ from receipt: {run_id}')
    return {'run': run_id, 'receipt_sha256': receipt_sha, 'artifact_hashes': {name: hashes[name] for name in names}}


def search(center, archive):
    assert_sealed(center)
    queries = [{'target': 'B39/U5605'}] + [{'q': key} for key in
        ('B28', '排序反转', '单层联合', '漏判', '原生干预', '归因', 'C022')]
    searches = []
    for params in queries:
        records = {}
        for offset in range(0, 6000, 200):
            args = params | {'offset': offset, 'limit': 200}
            page = archive.request('/runs?' + urlencode(args))
            for row in page['items']:
                records[row['id']] = {'title': row['plan']['title'], 'state': row['state'],
                                      'method': row['plan']['analysis']['method_version']}
            if len(records) >= page['total'] or not page['items']:
                break
        if len(records) != page['total']:
            raise ValueError('incomplete archive query')
        searches.append({'query': params, 'total': len(records), 'records': records})
    save(OUT / 'center-query.json', searches)


def register(center, archive):
    search(center, archive)
    scores = EXECUTION / 'score'
    data = {'score': checked_receipt(archive, PARENT, PARENT_SHA, scores,
            ('protocol.json', 'questions.json', 'case_results.json', 'rank-reversals.json', 'conclusion.json', 'frozen-predictors.private.json')),
            'train': checked_receipt(archive, TRAIN_RUN, TRAIN_SHA, EXECUTION.parents[1],
                                     ('case_results.json', 'frozen-validation-models.json'))}
    data['batches'] = {stage: verified_batch(stage, archive, active_code()) for stage in ('chunk_a', 'chunk_b')}
    save(OUT / 'source-verification.json', data)
    parent = archive.request('/runs/' + PARENT)['plan']
    plan = parent | {'title': 'C022 已见 96 属的 B28/B38 单层、联合、G/U 及 63 个倒序漏判复算',
        'objective': '区分哪个层和分项提高了末输入位 B39/U5605 的成对预测，逐对诊断已见漏判',
        'principle': '复用同一模型的两个采集回执和 40 属历史训练回执；用共同位移、单层、联合及分项换入比较',
        'hypothesis': '同属早层差的预测增益可由一层、两个 G/U 通道，或二者联合解释',
        'alternatives': '预测间隔不足、方向错、原生精度余项、G 与 U 的预测误差抵消，以及 B38 近邻读出优势',
        'criteria': '复现冻结 C 预测和全部 63 个稳健漏判；输出可复算的逐层逐分项结果，描述性分析，不作新独立确认',
        'dataset': parent['dataset'] | {'revision': 'observed-96-layer-and-channel-audit', 'exposure': 'observed 96; old confirmations and lockboxes excluded'},
        'analysis': {'method_version': RUN, 'code_sha256': file_sha(Path(__file__)), 'scoring_sha256': digest(METHOD),
            'selection': {'method': METHOD, 'source_receipts': data}, 'required_artifact_roles': sorted(set(ROLES.values()) | {'script'})}}
    validate_plan(plan)
    check = archive.preflight(plan)
    save(OUT / 'protocol.json', plan)
    save(OUT / 'preflight.json', check)
    if (any('same_analysis_key' in row['reasons'] for row in check['matches'])
            or not any(row['run_id'] == PARENT and 'same_acquisition_key' in row['reasons'] for row in check['matches'])):
        raise ValueError('archive did not recognize source acquisition or found exact duplicate')
    registration = archive.start(check, RUN, 'analysis_only', '复用 96 属原场，把联合预测拆到层和 G/U，并逐对追查旧 63 个漏判。新增前向 0。', PARENT)
    if registration['id'] != RUN or registration['state'] != 'running' or registration['plan_sha'] != digest(plan):
        raise ValueError('analysis registration differs from the preflight')
    save(OUT / 'registration.json', registration)


def training_matrix(rows, field):
    return np.array([[row['layers'][layer]['field_minus_museum'][field] for layer in ('B28', 'B38', 'B39')] for row in rows])


def fit_apply(train, test, columns):
    weights, bias = ridge(train[:, columns], train[:, 2])
    return test[:, columns] @ weights + bias, {'weights': weights.tolist(), 'bias': bias}


def metrics(y, estimates, pairs, left, actual_flip, robust):
    first, second = pairs
    delta = estimates[first] - estimates[second]
    floor = gap_floor(estimates[first])+gap_floor(estimates[second])
    calls = robust & (delta * left < 0) & (np.abs(delta) > floor)
    hits = calls & actual_flip
    return {'mae': float(np.mean(np.abs(estimates-y))), 'rho': spearman(estimates, y),
            'flips_called': int(calls.sum()), 'flips_hit': int(hits.sum()),
            'precision': float(hits.sum()/calls.sum()) if calls.any() else None,
            'recall': float(hits.sum()/actual_flip.sum())}, (delta, floor, calls, hits)


def extract_misses(genera, pairs, left, right, actual_flip, variants, details, true_err):
    i, j = pairs
    c_gap, c_floor, _, c_hit = details['both']
    missed = []
    for k in np.flatnonzero(actual_flip & ~c_hit):
        reason = ('tie' if c_gap[k] == 0 else 'right_sign_too_small' if c_gap[k]*right[k] > 0 else 'wrong_sign')
        first, second = int(i[k]), int(j[k])
        signed = true_err[first]-true_err[second]
        if not np.isclose(signed.sum(), right[k]-c_gap[k], rtol=0, atol=1e-12):
            raise ValueError('pair error decomposition failed')
        missed.append({'genera': [genera[first], genera[second]], 'museum_gap': float(left[k]),
                       'native_field_gap': float(right[k]), 'C_field_gap': float(c_gap[k]), 'C_gap_floor': float(c_floor[k]),
                       'C_miss_reason': reason, 'gap_error_gate_value_BF16_remainder': signed.tolist(),
                       'variant_field_gaps': {name: float(details[name][0][k]) for name in variants},
                       'variant_robust_hits': {name: bool(details[name][3][k]) for name in variants}})
    return missed


def analyze():
    _, _, roster, models = approved()
    phase3599 = read(EXECUTION.parents[1] / 'case_results.json')
    rows = observations({stage: EXECUTION / stage for stage in ('chunk_a', 'chunk_b')})
    genera = sorted(rows)
    train_ids = {r['family_id'] for r in phase3599}
    if len(train_ids) != 40 or len(genera) != 96 or train_ids.intersection(genera) or set(genera) != {r['family_id'] for r in roster}:
        raise ValueError('train/test genus identity differs')
    source, target, early, frozen, c_delta, _ = predictors(rows, models, genera)
    previous = {r['family_id']: r for r in read(EXECUTION / 'score/case_results.json')}
    if any(not np.array_equal(frozen[key], [previous[g]['predictions'][key] for g in genera]) for key in frozen):
        raise ValueError('frozen prediction did not reproduce')
    now = np.array([[*rows[g]['field']['b39_gu'], silu(rows[g]['field']['b39_gu'][0]), target[n]] for n, g in enumerate(genera)])
    true_delta = now[:, :2]-source[:, :2]
    coefficients = {}
    deltas = {'common': np.broadcast_to(models['common_GU_shift'], c_delta.shape), 'both': c_delta,
              'raw_B38': np.column_stack((early['g'][:, 1], early['u'][:, 1]))}
    for layer in ('B28', 'B38'):
        columns = [int(layer == 'B38')]
        fits = [fit_apply(training_matrix(phase3599, channel.upper()), early[channel], columns) for channel in ('g', 'u')]
        deltas[layer] = np.column_stack([v for v, _ in fits])
        coefficients[layer] = dict(zip(('G', 'U'), [c for _, c in fits], strict=True))
    test_product = np.array([[rows[g]['field'][f'{layer}_projection']['product']-
                              rows[g]['museum'][f'{layer}_projection']['product'] for layer in ('B28', 'B38')] for g in genera])
    train_product = training_matrix(phase3599, 'P_BF16')
    pred = dict(frozen)
    for label, columns in (('B28', [0]), ('B38', [1]), ('both', [0, 1])):
        step, coefficients['product_'+label] = fit_apply(train_product, test_product, columns)
        pred['product_'+label] = source[:, 3]+step
        pred[label] = model_pred(source, *deltas[label].T)
    pred['raw_B38'] = model_pred(source, *deltas['raw_B38'].T)
    for gl in ('common', 'B28', 'B38', 'both'):
        for ul in ('common', 'B28', 'B38', 'both'):
            pred[f'G_{gl}__U_{ul}'] = model_pred(source, deltas[gl][:, 0], deltas[ul][:, 1])
    pred['oracle_G'] = model_pred(source, true_delta[:, 0], c_delta[:, 1])
    pred['oracle_U'] = model_pred(source, c_delta[:, 0], true_delta[:, 1])
    pred['oracle_GU'] = model_pred(source, *true_delta.T)
    pairs = np.triu_indices(len(genera), 1)
    left, right, inverse, _, robust = order_pairs(source[:, 3], target, pairs)
    actual_flip = robust & inverse
    pairs_of = {name: metrics(target, vals, pairs, left, actual_flip, robust) for name, vals in pred.items()}
    summaries = {name: item[0] for name, item in pairs_of.items()}
    details = {name: item[1] for name, item in pairs_of.items()}
    missing = ('B28', 'B38', 'both', 'G_B38__U_common', 'G_common__U_B38', 'oracle_G', 'oracle_U', 'oracle_GU')
    estimated_gu = source[:, :2]+c_delta
    c_estimate = np.column_stack((estimated_gu, silu(estimated_gu[:, 0]), pred['both']))
    true_err = terms(c_estimate, now)
    missed = extract_misses(genera, pairs, left, right, actual_flip, missing, details, true_err)
    past_missed = {(r['genus_a'], r['genus_b']) for r in read(EXECUTION / 'score/rank-reversals.json')
                   if r['robust_both_native_gaps'] and r['native_inverse'] and not r['robust_inverse_predictions']['C']}
    if len(missed) != 63 or {tuple(r['genera']) for r in missed} != past_missed or summaries['C'] != summaries['both']:
        raise ValueError('prior C result or 63 misses did not reproduce')

    errors = {key: np.abs(value-target) for key, value in pred.items()}
    channel_g = ((errors['B']-errors['G_both__U_common'])+(errors['G_common__U_both']-errors['both']))/2
    channel_u = ((errors['B']-errors['G_common__U_both'])+(errors['G_both__U_common']-errors['both']))/2
    if not np.allclose(channel_g+channel_u, errors['B']-errors['both'], rtol=0, atol=1e-12):
        raise ValueError('channel contribution did not close')
    rules = METHOD['bootstrap']
    lengths = np.array([rows[g]['museum']['n_tokens'] for g in genera])
    rng = np.random.default_rng(rules['seed'])
    weights = np.zeros((rules['draws'], len(genera)))
    for length in np.unique(lengths):
        group = np.flatnonzero(lengths == length)
        weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), rules['draws'])

    def effect(values):
        draws = weights @ values / len(genera)
        return {'mean': float(values.mean()), 'descriptive_95_interval': np.quantile(draws, [.025, .975]).tolist()}

    delta_scores = {name: {channel: {'mae': float(np.mean(np.abs(y[:, j]-true_delta[:, j]))),
                                      'rho': spearman(y[:, j], true_delta[:, j])}
                           for j, channel in enumerate(('G', 'U'))} for name, y in deltas.items()}
    save(OUT / 'fit-coefficients.json', coefficients)
    save(OUT / 'missed_pairs.json', missed)
    save(OUT / 'case_results.json', [{'genus_id': g, 'frames': rows[g], 'native_GU_delta': true_delta[n].tolist(),
         'predicted_GU_deltas': {name: val[n].tolist() for name, val in deltas.items()},
         'predictions': {name: float(val[n]) for name, val in pred.items()},
         'C_error_gate_value_BF16_remainder': true_err[n].tolist()} for n, g in enumerate(genera)])
    np.savez(OUT / 'variant-predictions.npz', genus_ids=np.array(genera), target=target, **pred)
    save(OUT / 'conclusion.json', {'n_genera': 96, 'n_questions': 192, 'new_model_forwards': 0, 'native_robust_flips': int(actual_flip.sum()),
         'scores': summaries, 'GU_delta_scores': delta_scores,
         'MAE_gain': {'B38_over_B28': effect(errors['B28']-errors['B38']), 'both_over_B38': effect(errors['B38']-errors['both']),
                      'G_average_marginal': effect(channel_g), 'U_average_marginal': effect(channel_u)},
         'misses': {'n': len(missed), 'by_reason': dict(Counter(r['C_miss_reason'] for r in missed)),
                    'recovered_by_variant': {name: sum(r['variant_robust_hits'][name] for r in missed) for name in missing},
                    'absolute_gap_error_component_mean': np.abs([r['gap_error_gate_value_BF16_remainder'] for r in missed]).mean(axis=0).tolist(),
                    'genera_involved': len({g for r in missed for g in r['genera']})}})


def finish(center, archive):
    status = read(OUT / 'status.json')['status']
    files = ROLES | {Path(__file__).name: 'script', 'status.json': 'reproducibility'}
    manifest = OUT / 'archive-files.json'
    save(manifest, {'schema': 'research_test_files.v1', 'files': [{'path': name, 'role': role, 'retention': 'core'}
          for name, role in files.items() if (OUT / name).is_file()]})
    receipt = archive.submit(RUN, manifest, status, '已见 96 属逐层 G/U 与原有倒序漏判 CPU 复算，保留反例。')
    if not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified':
        raise ValueError('private result archival not verified')
    readback(center, OUT, RUN, receipt)
    for name in ('missed_pairs.json', 'case_results.json'):
        for item in receipt['artifacts']:
            if item['name'] == name:
                center.request('/api/test-archive/objects/' + item['sha256'], public=True, expected=401)
    assert_sealed(center)
    print(status, len(receipt['artifacts']), receipt['receipt_sha256'], flush=True)


def main(archive_only=False):
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    if archive_only:
        finish(center, archive)
        return
    checked_dir(OUT, 128*2**20, operation='C022 96 属逐层与逐分项原场分析')
    if (OUT / 'registration.json').exists():
        raise ValueError('existing registered run, use --archive-only to finish readback')
    OUT.mkdir(parents=True, exist_ok=True)
    register(center, archive)
    shutil.copyfile(Path(__file__), OUT / Path(__file__).name)
    shutil.copyfile(EXECUTION / 'score/questions.json', OUT / 'questions.json')
    start = monotonic()
    with (OUT / 'scoring.log').open('w', encoding='utf-8') as log:
        print(datetime.now(ZoneInfo('America/Chicago')).isoformat(), '0/96; parent receipts checked; CPU only', file=log, flush=True)
        try:
            analyze()
        except (ValueError, KeyError, AssertionError, OSError) as err:
            save(OUT / 'status.json', {'status': 'failed', 'failure': str(err), 'new_model_forwards': 0})
            print(f'failed: {err}', file=log, flush=True)
            finish(center, archive)
            raise
        print(f'96/96; completed in {monotonic()-start:.1f}s; remaining 0', file=log, flush=True)
    save(OUT / 'status.json', {'status': 'completed', 'new_model_forwards': 0})
    finish(center, archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-only', action='store_true')
    main(parser.parse_args().archive_only)
