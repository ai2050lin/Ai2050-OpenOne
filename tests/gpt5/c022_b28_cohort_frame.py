"""Analysis-only comparison of two already exposed C022 calibration cohorts."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import sys
from urllib.parse import urlencode

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c022_b20_successor_score import load_captures
from c022_b28_b38_analysis import lofo, score_predictions
from c022_b28_b38_preflight import RAW as OLD_PATH, SOURCE as OLD_RUN, check_sealed
from c022_b28_independent_score import capture_arrays
from c022_lockbox_native import TARGET_UNIT, ridge
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


RUN = 'c022-goodfire-b28-cohort-frame-v1'
OUTPUT = ROOT / 'tests/gpt5/result/c022_goodfire_b28_cohort_frame_v1'
NEW_RUN = 'c022-goodfire-b28-real-gu-120-v1-calibration'
NEW_PATH = OUTPUT.parent / 'c022_goodfire_b28_b38_decomposition_v1/independent-execution/calibration'
SOURCES = {
    'old32': (OLD_RUN, OLD_PATH, 32, '2627a114e47492734fd84ec6ba4224371fc8c5751c243e81dad206de679eb634'),
    'new40': (NEW_RUN, NEW_PATH, 40, 'ed12407ff01fb9186e29b85e9ec25e0e715da45d7fecf55d4b1d074b06fcdf0a'),
}
METHOD = {
    'target': 'last input token, B39/U5605 native BF16 product',
    'predictors': 'archived text features, common B28 RMS, and one native-weight projection product from B28 or B38',
    'historical_anchor': 'B28 prediction with B28 RMS and B38 with B38 RMS, both without frame on old32',
    'frame_factor': 'museum indicator included or omitted, with the same remaining variables and genera',
    'fit': 'existing alpha=1 ridge, train-only standardization, leave one genus out within each cohort, no tuning',
    'transfer': 'train full fixed model on one observed cohort, score the entire other observed cohort, both directions',
    'measure': 'pooled and within-frame Spearman with midranks, B28 minus B38 in each arm, row rank errors',
    'strata': 'retain all available genera and report length distribution; cohort also changes taxa and length mix',
    'evidence': 'exploratory contrast of archived cohorts, zero new forwards, no change to either gate or lockbox',
}
FILES = {'questions.json': 'questions', 'protocol.json': 'protocol', 'conclusion.json': 'results',
         'case_results.jsonl': 'case_results', 'run.log': 'log', 'c022_b28_cohort_frame.py': 'script',
         'source-verification.json': 'reproducibility', 'center-query.json': 'reproducibility',
         'preflight.json': 'reproducibility', 'registration.json': 'reproducibility'}


def verify_sources(archive):
    entries, plans, questions = {}, {}, {}
    for label, (run, path, n, expected_sha) in SOURCES.items():
        source = archive.request('/runs/' + run)
        receipt = archive.request('/runs/' + run + '/receipt?verify=true')
        if (source['state'] != 'completed' or receipt['archive_state'] != 'server_verified'
                or not receipt['readback_verified'] or receipt['receipt_sha256'] != expected_sha):
            raise ValueError('a calibration archive has changed')
        names = ['questions.json', 'captured-cases.json', 'conclusion.json', 'weight-geometry.npz']
        names += [f'{stem}-{i:02d}.npz' for stem in ('native', 'projections') for i in range(n // 8)]
        hashes = {name: file_sha(path / name) for name in names}
        archived = {item['name']: item['sha256'] for item in receipt['artifacts'] if item['availability'] == 'uploaded'}
        if any(archived.get(name) != sha for name, sha in hashes.items()):
            raise ValueError('one or more source files differ from the private archive')
        questions[label] = read(path / 'questions.json')
        plans[label] = source['plan']
        entries[label] = {'run_id': run, 'receipt_sha256': expected_sha, 'source_artifact_hashes': hashes,
                          'generation': source['plan']['acquisition']['generation']}
    a, b = (plans[label]['acquisition'] for label in SOURCES)
    for key in ('model_id', 'model_snapshot', 'tokenizer_sha256', 'precision'):
        if a[key] != b[key]:
            raise ValueError(f'calibrations differ in {key}')
    # The older capture resumed at row 8. This offset does not alter the forward settings of a row.
    settings = [{k: v for k, v in acq['generation'].items() if k != 'start_index'} for acq in (a, b)]
    if settings[0] != settings[1] or any(acq['generation'].get('start_index', 0) not in (0, 8) for acq in (a, b)):
        raise ValueError('calibration forward settings differ beyond the documented restart')
    samples = [row | {'cohort': label} for label, rows in questions.items() for row in rows]
    if len(samples) != 72 or len({row['family_id'] for row in samples}) != 72:
        raise ValueError('calibration cohorts must contain exactly 72 distinct genera')
    if any(row['split'] != 'calibration' for row in samples):
        raise ValueError('source is outside the authorized calibration scope')
    return entries, plans['new40'], samples


def register(archive, entries, source_plan, samples):
    history = []
    for key, value in [('target', 'B39/U5605'), ('q', 'B28'), ('q', 'B28 句式')]:
        items = []
        for offset in range(0, 1000, 100):
            query = urlencode({key: value, 'limit': 100, 'offset': offset})
            page = archive.request('/runs?' + query)
            items.extend({'id': row['id'], 'title': row['plan']['title'],
                          'method': row['plan']['analysis']['method_version'], 'state': row['state']}
                         for row in page.get('items', page.get('runs', [])))
            if len(items) >= page['total']:
                break
        if len({row['id'] for row in items}) != page['total']:
            raise ValueError('query coverage is incomplete')
        history.append({'query': {key: value}, 'total': page['total'], 'items': items})
        if any(row['method'] == RUN for row in items):
            raise ValueError('analysis already exists; resume the earlier record')
    save(OUTPUT / 'center-query.json', history)
    frozen = source_plan | {
        'title': 'C022 B28 优势消失的交叉复算：样本批次与显式句式控制',
        'objective': '区分加入句式指示与换一批校准属对 B28 相对 B38 排序的影响',
        'principle': '原场复用，固定共享文本与 RMS 基线，同批只开关句式列，同公式跨批对照和迁移',
        'hypothesis': '若显式句式列足以消除优势，旧批同题开关即应出现下降',
        'alternatives': 'RMS 口径、两批属与长度构成、句式内关联漂移，或多因素并存',
        'criteria': '复现两条历史锚点，汇报各臂样本、逐题误差和原值；探索性，不重开原门',
        'dataset': source_plan['dataset'] | {'revision': 'old32-new40-observed-cpu-v1', 'case_count': 72,
                                            'content_sha256': digest(samples), 'exposure': 'both_calibrations_observed',
                                            'split_manifest_sha256': digest([(r['item_id'], r['cohort']) for r in samples])},
        'family_ids': [r['family_id'] for r in samples],
        'analysis': {'method_version': RUN, 'code_sha256': file_sha(Path(__file__)), 'scoring_sha256': digest(METHOD),
                     'selection': {'sources': entries, 'method': METHOD}, 'required_artifact_roles': sorted(set(FILES.values()))},
    }
    validate_plan(frozen)
    save(OUTPUT / 'protocol.json', frozen)
    preflight = archive.preflight(frozen)
    save(OUTPUT / 'preflight.json', preflight)
    if any('same_analysis_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('exact analysis already exists, read back instead of rerunning')
    if not any(row['run_id'] == NEW_RUN and 'same_acquisition_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('reuse of the archive was not confirmed')
    registered = archive.start(preflight, RUN, 'analysis_only',
                               '只复用已公开给研究者的两个校准批次，隔离显式句式列的影响并检验跨批漂移。', NEW_RUN)
    if registered['id'] != RUN or registered['state'] != 'running' or registered['plan_sha'] != digest(frozen):
        raise ValueError('registration does not bind the frozen plan')
    save(OUTPUT / 'registration.json', registered)


def predictors(facts, y, checks, geometry, rms, p28, p38):
    frame = np.array([row['frame'] for row in facts])
    text = np.array([row['text_features'] for row in facts])
    if not checks.all() or set(frame) != {'museum', 'field'} or not np.isfinite(y).all():
        raise ValueError('native G/U or frame verification failed')
    designs = {key: {} for key in ('no_frame', 'with_frame')}
    for key, columns in [('no_frame', [text, rms]), ('with_frame', [text, frame == 'museum', rms])]:
        designs[key] = {'base': np.column_stack(columns), 'b28': np.column_stack((*columns, p28)),
                        'b38': np.column_stack((*columns, p38))}
    return {'facts': facts, 'y': y, 'frames': frame, 'geometry': geometry, 'designs': designs}


def analyze():
    old, y, ok, geometry, x, projected, _ = load_captures(OLD_PATH)
    old_anchors = read(OLD_PATH / 'conclusion.json')['scores']
    for layer in (28, 38):
        name = f'b{layer}_gu'
        score = score_predictions(lofo(x[name], y), y, np.array([r['frame'] for r in old]))['rho']
        if abs(score - old_anchors[name]['spearman']) > 1e-12:
            raise ValueError('original 32-genus anchor did not reproduce')
    old_data = predictors(old, y, ok, geometry, x['b28_gu'][:, -2], x['b28_gu'][:, -1],
                          projected['b38_product_bf16'][:, TARGET_UNIT])
    new, y, _, ok, new_geometry, _, _ = capture_arrays(NEW_PATH)
    for key in ('normalization_bf16', 'normalization_eps', 'target_weights_bf16'):
        if not np.array_equal(geometry[key], new_geometry[key]):
            raise ValueError('projection weights or normalization differ')
    new_data = predictors(new, y, ok, new_geometry, [r['b28_rms'] for r in new],
                          [r['b28_product'] for r in new], [r['b38_product'] for r in new])
    data = {'old32': old_data, 'new40': new_data}
    result, rows = {}, []
    for dest, target in data.items():
        source = next(name for name in data if name != dest)
        donor = data[source]
        y, frames = target['y'], target['frames']
        metrics, predictions = {}, {}
        for frame_mode, design in target['designs'].items():
            for fit in ('within', 'transfer'):
                arm = f'{fit}_{frame_mode}'
                predicted = {}
                for name, matrix in design.items():
                    if fit == 'within':
                        predicted[name] = lofo(matrix, y)
                    else:
                        w, bias = ridge(donor['designs'][frame_mode][name], donor['y'])
                        predicted[name] = matrix @ w + bias
                metrics[arm] = {name: score_predictions(p, y, frames) for name, p in predicted.items()}
                metrics[arm]['b28_minus_b38'] = metrics[arm]['b28']['rho'] - metrics[arm]['b38']['rho']
                errors = {name: np.abs(rankdata(p) - rankdata(y)) for name, p in predicted.items()}
                predictions[arm] = (predicted, errors)
        for i, fact in enumerate(target['facts']):
            rows.append({key: fact[key] for key in ('case_id', 'family_id', 'frame', 'position', 'input_token_id')}
                        | {'cohort': dest, 'source_run_id': SOURCES[dest][0], 'target_bf16': float(y[i]),
                           'b28_product': float(target['designs']['with_frame']['b28'][i, -1]),
                           'b38_product': float(target['designs']['with_frame']['b38'][i, -1]),
                           'native_trace_missing_reason': 'Parent capture has named BF16 endpoints, no registered same-case trace ID.',
                           'predictions': {arm: {name: {'prediction': float(values[i]), 'abs_rank_error': float(errors[name][i])}
                                                 for name, values in predicted.items()}
                                           for arm, (predicted, errors) in predictions.items()}})
        result[dest] = {'n': len(y), 'from_cohort': source, 'scores': metrics,
                        'frame_lengths': {frame: sorted(r['position'] + 1 for r in target['facts'] if r['frame'] == frame)
                                          for frame in ('museum', 'field')}}
    archived = read(NEW_PATH / 'conclusion.json')['scores']
    matched = result['new40']['scores']['within_with_frame']
    for layer, ref in [('b28', 'b28_product'), ('b38', 'b38_product')]:
        if abs(matched[layer]['rho'] - archived[ref]['rho']) > 1e-12:
            raise ValueError('original 40-genus anchor did not reproduce')
    return {'result': result, 'old_anchors': {k: old_anchors[k]['spearman'] for k in ('b28_gu', 'b38_gu')},
            'new_anchor_verified': True, 'scope': METHOD['evidence'], 'model_forwards': 0}, rows


def main():
    if (OUTPUT / 'registration.json').exists():
        raise ValueError('analysis already registered; recover or read back the same run')
    checked_dir(OUTPUT, 32 * 2**20, operation='C022 已见校准原场交叉复算')
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    check_sealed(center)
    center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent', expected=404)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    entries, plan, samples = verify_sources(archive)
    save(OUTPUT / 'source-verification.json', entries)
    save(OUTPUT / 'questions.json', samples)
    register(archive, entries, plan, samples)
    copyfile(Path(__file__), OUTPUT / Path(__file__).name)
    with (OUTPUT / 'run.log').open('w', encoding='utf-8') as log:
        print(datetime.now().isoformat(), '72 校准原题输入已验签，开始 CPU 复算。', flush=True, file=log)
        try:
            result, rows = analyze()
        except Exception as exc:
            result = {'state': 'failed', 'reason': str(exc), 'model_forwards': 0}
            rows = []
            status = 'failed'
        else:
            status = 'completed'
        save(OUTPUT / 'conclusion.json', result)
        (OUTPUT / 'case_results.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                                                   encoding='utf-8')
        print(datetime.now().isoformat(), status, f'{len(rows)}/72', flush=True, file=log)
    manifest = OUTPUT / 'archive-files.json'
    save(manifest, {'schema': 'research_test_files.v1', 'files': [{'path': name, 'role': role, 'retention': 'core'}
                                                                for name, role in FILES.items()]})
    receipt = archive.submit(RUN, manifest, status, '72 道已见校准原题的批次与显式句式列交叉复算。')
    if receipt['archive_state'] != 'server_verified' or not receipt['readback_verified']:
        raise ValueError('archive is awaiting verified readback')
    center.request('/api/test-archive/runs/' + RUN, public=True, expected=401)
    checked = []
    for item in receipt['artifacts']:
        body = center.request('/api/test-archive/objects/' + item['sha256'], raw=True)
        if len(body) != item['size'] or hashlib.sha256(body).hexdigest() != item['sha256']:
            raise ValueError('downloaded artifact size or hash mismatch')
        checked.append(item['name'])
    save(OUTPUT / 'readback.json', {'run_id': RUN, 'receipt_sha256': receipt['receipt_sha256'], 'status': status,
                                   'readback_objects': checked, 'external_participation': False})
    print(status, receipt['receipt_sha256'], flush=True)


if __name__ == '__main__':
    main()
