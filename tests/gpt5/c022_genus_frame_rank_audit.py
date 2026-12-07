"""Compare frame-wide shifts and genus-specific ordering on archived C022 pairs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import shutil
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from c022_genus_frame_transfer_score import load_archive
from c022_lockbox_native import ridge
from c022_b28_b38_preflight import check_sealed
from draft_c022_b28_genus_frame_transfer import OUT as PARENT
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.fleet_checker import spearman
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


RUN = 'c022-goodfire-paired-frame-rank-audit-v1'
OUT = PARENT.parent / 'c022_goodfire_paired_frame_rank_audit_v1'
SOURCE = 'c022-b28-b38-genus-frame-transfer-v1-calibration'
SOURCE_SHA = '6271bb72aee4df09834c22bdc4acd0d53869db8571396db5e1ff624c6fabe5d1'
RAW = PARENT / 'execution/calibration'
LAYERS = ('B28', 'B38', 'B39')
FIELDS = ('G', 'U', 'SiLU_G_F64', 'P_BF16')
METHOD = {'target': 'last actual input token, B39/U5605', 'contrast': 'field minus museum, same genus and species',
          'rank': 'Spearman, count all strict pair reversals and ties; robust if both gaps exceed summed local BF16 ULPs',
          'position': 'same logical position and final token ID by pair',
          'product': 'P = SiLU(G)U + BF16 endpoint remainder, exact symmetric decomposition of paired finite difference',
          'common_shift': 'leave-genus-out mean shift, positive affine, and common G/U shifts propagated through SiLU product',
          'common_shift_rank': 'leave both genera out of mean G and U estimates; predict if both gaps exceed summed ULPs',
          'rank_predictor': 'freeze the original leave-genus-out predictions, normalize ranks in each frame and split rank-covariance change',
          'secondary': 'fit alpha=1 ridge for B39 G/U deviations from common shift using B28/B38 paired same-channel changes',
          'bootstrap': '10000 genus resamples, one matrix of weights for all robust reversal rates, pair counts are dependent',
          'purpose': 'descriptive reuse of observed calibration, no confirmation decision', 'seed': 3599}
FILES = {'questions.json': 'questions', 'case_results.json': 'case_results', 'rank-reversals.json': 'derived',
         'endpoint-score-details.json': 'derived', 'conclusion.json': 'results', 'frozen-validation-models.json': 'reproducibility',
         'protocol.json': 'protocol', 'preflight.json': 'reproducibility', 'registration.json': 'reproducibility',
         'center-query.json': 'reproducibility', 'source-verification.json': 'reproducibility', 'analysis.log': 'log',
         Path(__file__).name: 'script', 'c022_genus_frame_transfer_score.py': 'script', 'c022_lockbox_native.py': 'script'}


def assert_sealed(center):
    check_center(center, '1.0.53')
    check_sealed(center)
    for prior in ('c022-b28-b38-genus-frame-transfer-v1-independent', 'c022-goodfire-b28-real-gu-120-v1-independent'):
        center.request('/api/test-archive/runs/' + prior, expected=404)


def preflight(center, archive):
    assert_sealed(center)
    parent = archive.request('/runs/' + SOURCE)
    receipt = archive.request('/runs/' + SOURCE + '/receipt?verify=true')
    if (parent['state'] != 'completed' or receipt['archive_state'] != 'server_verified'
            or receipt['receipt_sha256'] != SOURCE_SHA or not receipt['readback_verified']):
        raise ValueError('approved parent calibration identity or receipt differs')
    scripts = ('c022_genus_frame_transfer_score.py', 'c022_lockbox_native.py')
    artifact_names = ['questions.json', 'captured-cases.json', 'case_results.json', 'conclusion.json', 'weight-geometry.npz', *scripts]
    artifact_names += [f'{tag}-{i:02d}.npz' for tag in ('native', 'projections') for i in range(10)]
    hashes = {name: file_sha(RAW / name) for name in artifact_names}
    present = {a['name']: a['sha256'] for a in receipt['artifacts'] if a['availability'] == 'uploaded'}
    if any(present.get(name) != value for name, value in hashes.items()):
        raise ValueError('a local input differs from the receipt-bound native fields')
    if any(file_sha(Path(__file__).with_name(name)) != hashes[name] for name in scripts):
        raise ValueError('the reused load/score routine differs from the archived calibration version')
    source = {'run_id': SOURCE, 'receipt_sha256': SOURCE_SHA, 'artifact_hashes': hashes}
    save(OUT / 'source-verification.json', source)
    searches = []
    for key, value in [('target', 'B39/U5605'), ('q', 'B28'), ('q', '排序反转'), ('q', '整体偏移'), ('q', '跨句式')]:
        records = []
        for offset in range(0, 4000, 200):
            query = urlencode({key: value, 'limit': 200, 'offset': offset})
            page = archive.request('/runs?' + query)
            records.extend({'run_id': row['id'], 'title': row['plan']['title'], 'analysis': row['plan']['analysis']['method_version']}
                           for row in page.get('items', page.get('runs', [])))
            if len(records) >= page['total']:
                break
        if len({row['run_id'] for row in records}) != page['total']:
            raise ValueError('incomplete archive query coverage')
        searches.append({'query': {key: value}, 'total': page['total'], 'records': records})
    save(OUT / 'center-query.json', searches)
    plan = parent['plan'] | {'title': 'C022 同属双句式 G/U 逐属复算与稳健排序反转',
        'objective': '区分 B28/B38 对 B39/U5605 预测失稳的全局偏移、共同非线性与属内秩漂移',
        'principle': '复用已观测 40 属 80 道题；对照同属同词同位的两个句式的 G/U、乘积和严格次序',
        'hypothesis': '单一同向变换保序；共同 G/U 位移经非线性可能产生一部分反转',
        'alternatives': '分属变化、模型投影差异、接近 BF16 格点、按样本拟合波动',
        'criteria': '重现原生验证和原预测分数，输出成对原值、反转及余项，当前仅作探索',
        'dataset': parent['plan']['dataset'] | {'revision': 'observed-40-genera-rank-audit-v1', 'exposure': 'observed calibration only'},
        'analysis': {'method_version': RUN, 'code_sha256': file_sha(Path(__file__)), 'scoring_sha256': digest(METHOD),
                     'selection': {'method': METHOD, 'source': source}, 'required_artifact_roles': sorted(set(FILES.values()))}}
    validate_plan(plan)
    save(OUT / 'protocol.json', plan)
    result = archive.preflight(plan)
    save(OUT / 'preflight.json', result)
    if (any('same_analysis_key' in row['reasons'] for row in result['matches'])
            or not any(row['run_id'] == SOURCE and 'same_acquisition_key' in row['reasons'] for row in result['matches'])):
        raise ValueError('exact duplicate exists or parent acquisition was not recognized')
    registered = archive.start(result, RUN, 'analysis_only', '复用 40 属原场，新增同属模型得分与 G/U、乘积的秩反转诊断；新前向 0。', SOURCE)
    if registered['id'] != RUN or registered['state'] != 'running' or registered['plan_sha'] != digest(plan):
        raise ValueError('unexpected registration')
    save(OUT / 'registration.json', registered)


def silu(g):
    return g * expit(g)


def terms(start, end):
    g0, u0, s0, p0 = start.T
    g1, u1, s1, p1 = end.T
    gate = (s1-s0)*(u1+u0)/2
    value = (u1-u0)*(s1+s0)/2
    rounding = (p1-s1*u1)-(p0-s0*u0)
    if not np.allclose(gate+value+rounding, p1-p0, rtol=0, atol=1e-12):
        raise ValueError('G/U/product finite-difference identity failed')
    return np.column_stack((gate, value, rounding))


def gap_floor(values):
    # Conservative one-step upper spacing at each BF16 endpoint; sum two endpoints.
    _, exponent = np.frexp(np.abs(values))
    spacing = np.where(values == 0, -133, np.maximum(exponent-8, -133))
    return np.ldexp(np.ones_like(values), spacing)


def order_pairs(museum, field, pairs):
    i, j = pairs
    left, right = museum[i]-museum[j], field[i]-field[j]
    finite = (left != 0) & (right != 0)
    inversion = finite & (np.sign(left) != np.sign(right))
    safe = ((np.abs(left) > gap_floor(museum[i])+gap_floor(museum[j]))
            & (np.abs(right) > gap_floor(field[i])+gap_floor(field[j])))
    return left, right, inversion, finite, safe


def boot_interval(inversion, safe, pairs, counts):
    i, j = pairs
    rates = []
    for offset in range(0, len(counts), 250):
        block = counts[offset:offset+250]
        multiplicity = block[:, i] * block[:, j]
        den = multiplicity[:, safe].sum(axis=1)
        num = multiplicity[:, safe & inversion].sum(axis=1)
        rates.extend(num[den > 0]/den[den > 0])
    return np.quantile(rates, (.025, .975)).tolist() if rates else None


def basic_stats(a, b, pairs, counts, measure):
    signs = order_pairs(a, b, pairs)
    _, _, inverse, comparable, safe = signs
    delta = b-a
    energy = (delta**2).mean()
    retained = {'mean_by_frame': [float(a.mean()), float(b.mean())], 'mean_delta': float(delta.mean()),
                'delta_rms': float(np.sqrt(energy)), 'mean_shift_share_of_delta_energy': float(delta.mean()**2/energy) if energy else None,
                'delta_positive': int((delta > 0).sum()), 'delta_negative': int((delta < 0).sum()),
                'spearman_between_frames': spearman(a, b), 'strict_pairs': int(comparable.sum()),
                'strict_inversions': int(inverse.sum()), 'ties_in_one_or_both': int((~comparable).sum())}
    if measure != 'SiLU_G_F64':
        retained.update(robust_pairs=int(safe.sum()), robust_inversions=int((safe & inverse).sum()),
                        robust_rate_interval95=boot_interval(inverse, safe, pairs, counts))
    return retained, signs


def model_pred(source, dg, du):
    return source[:, 3]+silu(source[:, 0]+dg)*(source[:, 1]+du)-source[:, 2]*source[:, 1]


def shift_comparison(a, b, pairs):
    ng = len(a)
    delta = b-a
    leave_one_g, leave_one_u, _, leave_one_p = ((delta.sum(axis=0)-delta)/(ng-1)).T
    additive = a[:, 3]+leave_one_p
    common_gu = model_pred(a, leave_one_g, leave_one_u)
    affine = np.empty(ng)
    for i in range(ng):
        train = np.arange(ng) != i
        x, y = a[train, 3], b[train, 3]
        slope = max(0, float(np.cov(x, y, ddof=0)[0, 1]/np.var(x))) if np.var(x) else 0.
        affine[i] = (a[i, 3]-x.mean())*slope+y.mean()
    i, j = pairs
    g, u = ((delta.sum(axis=0)-delta[i]-delta[j])/(ng-2))[:, :2].T
    pi, pj = model_pred(a[i], g, u), model_pred(a[j], g, u)
    pred_diff = pi-pj
    left, right, actual, _, robust = order_pairs(a[:, 3], b[:, 3], pairs)
    pred_robust = np.abs(pred_diff) > gap_floor(pi)+gap_floor(pj)
    predicts_inversion = pred_robust & (np.sign(left) != np.sign(pred_diff)) & robust
    found = actual & predicts_inversion
    output = {'mae_source_unadjusted': float(np.abs(a[:, 3]-b[:, 3]).mean()),
              'mae_LOO_product_shift': float(np.abs(additive-b[:, 3]).mean()),
              'mae_LOO_positive_product_affine': float(np.abs(affine-b[:, 3]).mean()),
              'mae_LOO_common_GU_shift': float(np.abs(common_gu-b[:, 3]).mean()),
              'common_GU_lookahead_free_robust_inversions_predicted': int(predicts_inversion.sum()),
              'common_GU_lookahead_free_robust_inversions_hit': int(found.sum()),
              'robust_actual_inversions_total': int((robust & actual).sum()),
              'robust_inversions_unexplained_by_common_GU': int((robust & actual & ~predicts_inversion).sum())}
    return output, {'raw_copy': a[:, 3], 'product_shift': additive, 'positive_affine': affine, 'common_gu': common_gu}, pred_diff


def normalized_ranks(values):
    a = rankdata(values)
    a -= a.mean()
    return a/np.linalg.norm(a)


def rho_decomposition(p0, p1, y0, y1):
    a, b, c, d = map(normalized_ranks, (p0, p1, y0, y1))
    same, cross = a@c, b@d
    prediction_move, target_move = (b-a)@(c+d)/2, (a+b)@(d-c)/2
    if not np.isclose(cross-same, prediction_move+target_move, atol=1e-12):
        raise ValueError('rank covariance decomposition did not close')
    return {'same_frame_rho': float(same), 'cross_frame_rho': float(cross),
            'prediction_rank_change_term': float(prediction_move), 'target_rank_change_term': float(target_move),
            'same_prediction_vs_other_target': float(a@d), 'other_prediction_vs_same_target': float(b@c)}


def validation_models(blocks):
    source, target = blocks['B39']
    dy = target[:, :2]-source[:, :2]
    features = [np.column_stack([blocks[layer][1][:, c]-blocks[layer][0][:, c] for layer in ('B28', 'B38')])
                for c in (0, 1)]
    estimates = np.empty_like(dy)
    coefs = []
    for channel, x in enumerate(features):
        w, intercept = ridge(x, dy[:, channel])
        coefs.append({'weights_B28_B38': w.tolist(), 'bias': intercept})
        for i in range(len(dy)):
            train = np.arange(len(dy)) != i
            w, intercept = ridge(x[train], dy[train, channel])
            estimates[i, channel] = x[i] @ w + intercept
    pred = model_pred(source, *estimates.T)
    return {'common_GU_shift': dy.mean(axis=0).tolist(), 'paired_early_shift_ridge': coefs,
            'source_run': SOURCE, 'source_receipt_sha256': SOURCE_SHA, 'selection': 'all 40 already exposed genera'}, pred


def analyze():
    facts, y, native_ok, indices, families, _, _, _ = load_archive(RAW, 'calibration')
    old = {row['case_id']: row for row in read(RAW / 'case_results.json')}
    saved = read(RAW / 'conclusion.json')['scores']
    if len(families) != 40 or not native_ok.all() or any(old[f['case_id']]['native_truth'] != float(n) for f, n in zip(facts, y, strict=True)):
        raise ValueError('exact native parent endpoints did not reproduce')
    blocks = {}
    for layer in LAYERS:
        g, u = (np.array([f['b39_gu'] for f in facts]).T if layer == 'B39'
                else np.array([[f[f'{layer}_projection'][m] for m in ('g', 'u')] for f in facts]).T)
        product = y if layer == 'B39' else np.array([f[f'{layer}_projection']['product'] for f in facts])
        joint = np.column_stack((g, u, silu(g), product))
        blocks[layer] = [joint[indices[frame]] for frame in ('museum', 'field')]
    pairs = np.triu_indices(len(families), 1)
    draws = np.random.default_rng(METHOD['seed']).multinomial(len(families), np.full(len(families), 1/len(families)), 10000)
    summary, signs, derived, details = {}, {}, {}, {}
    for layer, (source, target) in blocks.items():
        summary[layer], signs[layer] = {}, {}
        for col, field in enumerate(FIELDS):
            summary[layer][field], signs[layer][field] = basic_stats(source[:, col], target[:, col], pairs, draws, field)
        val = terms(source, target)
        shift, predictions, pair_shift = shift_comparison(source, target, pairs)
        derived[layer] = (val, predictions, pair_shift)
        summary[layer].update({'common_shift_diagnostics': shift,
            'mean_abs_gate_value_remainder_terms': np.abs(val).mean(axis=0).tolist(),
            'term_signed_means': val.mean(axis=0).tolist(),
            'G_branch_changes': int(np.count_nonzero((source[:, 0] < -1.2784645428) != (target[:, 0] < -1.2784645428))),
            'U_negativity_changes': int(np.count_nonzero((source[:, 1] < 0) != (target[:, 1] < 0)))})
    for layer in ('B28', 'B38'):
        details[layer] = {}
        for a, b in (('museum', 'field'), ('field', 'museum')):
            key = f'{layer}:{a}:native'
            p, q = [np.array([old[facts[i]['case_id']]['predictions'][key]['value'] for i in indices[f]]) for f in (a, b)]
            split = rho_decomposition(p, q, y[indices[a]], y[indices[b]])
            if (abs(split['same_frame_rho']-saved[layer][a]['by_test_frame'][a]['native']['rho']) > 1e-12
                    or abs(split['cross_frame_rho']-saved[layer][a]['by_test_frame'][b]['native']['rho']) > 1e-12):
                raise ValueError('archived prediction scores did not reproduce')
            details[layer][a+'_to_'+b] = split
        start, end = blocks[layer]
        native_start, native_end = blocks['B39']
        summary[layer]['paired_delta_vs_native_same_quantity_rho'] = {key: spearman((end-start)[:, q], (native_end-native_start)[:, q])
                                                                       for q, key in enumerate(FIELDS)}

    frozen, pred = validation_models(blocks)
    save(OUT / 'frozen-validation-models.json', frozen)
    _, real = blocks['B39']
    summary['B39']['mae_LOO_pair_specific_early_GU_delta'] = float(np.abs(pred-real[:, 3]).mean())
    genus_rows, inversion_rows = [], []
    i_all, j_all = pairs
    native_a, native_b, native_inversions, _, native_safe = signs['B39']['P_BF16']
    by_layers = {}
    for layer in ('B28', 'B38'):
        a, b, invert, comparable, safe = signs[layer]['P_BF16']
        target_set = native_inversions & native_safe
        by_layers[layer] = {'same_direction_before_and_after': int((target_set & (np.sign(a) == np.sign(native_a))
                                                            & (np.sign(b) == np.sign(native_b))).sum()),
                            'also_flipped_early_any_direction': int((target_set & invert).sum()),
                            'robustly_also_flipped_early_any_direction': int((target_set & invert & safe).sum()),
                            'early_preserved_strict_order': int((target_set & comparable & ~invert).sum())}
    for k, (i, j) in enumerate(zip(i_all, j_all, strict=True)):
        if not any(signs[layer]['P_BF16'][2][k] for layer in LAYERS):
            continue
        inversion_rows.append({'genus_a': families[i], 'genus_b': families[j], 'native_minimum_gap': float(min(abs(native_a[k]), abs(native_b[k]))),
            'by_layer': {layer: {'museum_difference': float(signs[layer]['P_BF16'][0][k]),
                'field_difference': float(signs[layer]['P_BF16'][1][k]), 'strict_inversion': bool(signs[layer]['P_BF16'][2][k]),
                'robust_gap_both_frames': bool(signs[layer]['P_BF16'][4][k]), 'common_GU_predicted_field_difference': float(derived[layer][2][k])}
                for layer in LAYERS}})
    for j, genus in enumerate(families):
        row = {'family_id': genus, 'frames': {frame: {k: facts[ix[j]][k] for k in ('case_id', 'taxon', 'n_tokens', 'position', 'input_token_id')}
                                              for frame, ix in indices.items()}, 'layers': {}}
        for layer, (a, b) in blocks.items():
            mech, estimates, _ = derived[layer]
            row['layers'][layer] = {'museum': dict(zip(FIELDS, a[j].tolist())), 'field': dict(zip(FIELDS, b[j].tolist())),
                'field_minus_museum': dict(zip(FIELDS, (b[j]-a[j]).tolist())),
                'paired_product_gate_value_remainder': mech[j].tolist(),
                'field_prediction_from_museum': {key: float(val[j]) for key, val in estimates.items()}}
        for early, late in zip(LAYERS, LAYERS[1:]):
            a, b = blocks[early], blocks[late]
            row[f'{early}_to_{late}'] = {frame: {'endpoint_change': dict(zip(FIELDS, (b[k][j]-a[k][j]).tolist())),
                  'product_gate_value_remainder': terms(a[k][j:j+1], b[k][j:j+1])[0].tolist()}
                  for k, frame in enumerate(('museum', 'field'))}
        genus_rows.append(row)
    save(OUT / 'case_results.json', genus_rows)
    save(OUT / 'rank-reversals.json', inversion_rows)
    save(OUT / 'endpoint-score-details.json', details)
    save(OUT / 'conclusion.json', {'n_genera': len(families), 'n_rows': len(facts), 'new_model_forwards': 0,
         'layers': summary, 'early_order_on_robust_native_inversions': by_layers, 'source_archive': SOURCE})


def finalize(center, archive, status):
    manifest = OUT / 'archive-files.json'
    save(manifest, {'schema': 'research_test_files.v1', 'files': [{'path': path, 'role': role, 'retention': 'core'}
            for path, role in FILES.items() if (OUT / path).is_file()]})
    receipt = archive.submit(RUN, manifest, status, '复用 40 属、80 原题，比较统一偏移与稳健秩反转，无模型前向。')
    if not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified':
        raise ValueError('private readback missing or incomplete')
    center.request('/api/test-archive/runs/' + RUN, public=True, expected=401)

    def verified(item):
        data = Center(CENTER, TOKEN_FILE).request('/api/test-archive/objects/' + item['sha256'], raw=True)
        if len(data) != item['size'] or sha256(data).hexdigest() != item['sha256']:
            raise ValueError('mismatched private archive object')
        return item['name']

    with ThreadPoolExecutor(max_workers=4) as threads:
        objects = list(threads.map(verified, receipt['artifacts']))
    assert_sealed(center)
    save(OUT / 'readback.json', {'run_id': RUN, 'receipt_sha256': receipt['receipt_sha256'], 'objects': objects,
                               'old_seals_closed': True, 'external_participation': False})
    print(status, len(objects), receipt['receipt_sha256'], flush=True)


def main():
    if (OUT / 'registration.json').exists():
        raise ValueError('registered analysis already exists; continue its readback, do not rerun')
    checked_dir(OUT, 128*2**20, operation='C022 已见双句式原场复算')
    center, archive = Center(CENTER, TOKEN_FILE), Client(CENTER, token_file=TOKEN_FILE)
    preflight(center, archive)
    shutil.copyfile(RAW / 'questions.json', OUT / 'questions.json')
    shutil.copyfile(Path(__file__), OUT / Path(__file__).name)
    for name in ('c022_genus_frame_transfer_score.py', 'c022_lockbox_native.py'):
        shutil.copyfile(RAW / name, OUT / name)
    with (OUT / 'analysis.log').open('w', encoding='utf-8') as log:
        print(datetime.now(ZoneInfo('America/Chicago')).isoformat(), 'verified source, CPU only', file=log, flush=True)
        analyze()
        print(datetime.now(ZoneInfo('America/Chicago')).isoformat(), '40/40 paired genera, 80/80 rows', file=log, flush=True)
    finalize(center, archive, 'completed')


if __name__ == '__main__':
    main()
