"""Read back the authorized 32-genus capture and register an analysis-only comparison."""

from urllib.error import HTTPError
from urllib.parse import urlencode

from c022_b20_residual_preflight import OUTPUT as PARENT_OUTPUT
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


SOURCE = 'c022-goodfire-b38-real-gu-96-v1-calibration-resume'
CONFIRM = 'c022-goodfire-b38-real-gu-96-v1-confirm'
RUN = 'c022-goodfire-b28-b38-gu-decomposition-v1'
RAW = PARENT_OUTPUT / 'successor-execution/calibration-resume'
OUTPUT = ROOT / 'tests/gpt5/result/c022_goodfire_b28_b38_decomposition_v1'
METHOD = {
    'readouts': ['B20', 'B28', 'B36', 'B38', 'B39 native MLP input'],
    'unit': 'B39/U5605', 'n': 32, 'frozen_source_receipt': '2627a114e47492734fd84ec6ba4224371fc8c5751c243e81dad206de679eb634',
    'measures': ['raw G, U, gate and product vs B39 counterparts or target', 'signed rank, scale, frame, sign',
                 'fold local ridge variants common text and crossed B28/B38 RMS baselines',
                 'B28/B38 gate-value recombinations at shared B38 RMS, symmetric delta decomposition',
                 'B38/B39 diagnostic analytical projection and symmetric residual/RMS change',
                 'paired within-frame bootstrap of frozen out-of-fold predictions'],
    'scope': 'exploratory analysis of already observed genera; no model forward, new splits or old holdout scoring',
    'seed': 20261129, 'bootstrap_n': 10000,
}


def check_sealed(center):
    center.request('/api/test-archive/runs/' + CONFIRM, expected=404)
    boxes = {row['heldout_set'] for row in center.request('/api/fleet/heldout')['heldout']}
    if {'C022-v3-goodfire', 'C022-v3-colour-memory'} & boxes:
        raise ValueError('the original C022 v3 box metadata changed')
    assert center.request('/api/fleet/state', public=True)['external_participation'] is False


def main():
    checked_dir(OUTPUT, 128*2**20, operation='C022 原场分层分项复算')
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    check_sealed(center)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    source = archive.request('/runs/' + SOURCE)
    receipt = archive.request('/runs/' + SOURCE + '/receipt?verify=true')
    closure = read(RAW / 'calibration-closed.json')
    if (source['state'] != 'completed' or not receipt['readback_verified'] or receipt['archive_state'] != 'server_verified'
            or receipt['receipt_sha256'] != METHOD['frozen_source_receipt'] or closure['technical_gate_pass_count'] != 32
            or closure['confirmation_run_exists'] or closure['calibration_gate_passed']):
        raise ValueError('source identity or protected scope differs')
    names = ['questions.json', 'case_results.json', 'captured-cases.json', 'protocol.json', 'conclusion.json',
             'resume-lineage.json', 'weight-geometry.npz'] + [f'{stem}-{k:02d}.npz' for stem in ('native', 'projections') for k in range(4)]
    digests = {name: file_sha(RAW / name) for name in names}
    if any(not any(r['name'] == name and r['sha256'] == sha for r in receipt['artifacts'])
           for name, sha in digests.items()):
        raise ValueError('a local native or projected field differs from the protected archive')
    history = []
    for mode, query in (('runs', {'target': 'B39/U5605'}), ('runs', {'q': 'B28 G/U'}),
                        ('runs', {'q': 'B28 B38'}), ('history', {'q': 'U5605'}), ('history', {'q': 'B28 G/U'})):
        result = archive.request('/' + mode + '?' + urlencode({**query, 'limit': 100}))
        history.append({'mode': mode, 'query': query, 'total': result['total'],
                        'items': [{'id': item.get('id', item.get('record_id')),
                                   'title': item.get('title', item.get('plan', {}).get('title'))}
                                  for item in result.get('runs', result.get('items', result.get('records', [])))]})
    save(OUTPUT / 'center-query.private.json', {'sources': history, 'sealed': True, 'external_participation': False})
    plan = source['plan'] | {'title': 'C022 B28 与 B38 的 G、U 和门控乘积比较',
        'objective': '解释同一 32 属上 B28 次要读出强于 B38 主读出的来源及适用范围',
        'principle': '冻结原场，比较原生同一参数向量的逐层投影与训练折内的分项预测',
        'hypothesis': 'B28 的值通道或门控相乘对 B39/U5605 的排序保持更多线索',
        'alternatives': '文本及 RMS 共变、句式或少量样本导致观察差别',
        'criteria': '完整重算 32 已见属，明示配对反例和统计边界，无新科学过门判定',
        'family_ids': [r['family_id'] for r in read(RAW / 'questions.json')],
        'dataset': source['plan']['dataset'] | {'revision': 'assembled-32-analysis-only', 'case_count': 32,
                   'split_manifest_sha256': digest([r['item_id'] for r in read(RAW / 'questions.json')])},
        'analysis': {'method_version': RUN, 'code_sha256': file_sha(ROOT / 'tests/gpt5/c022_b28_b38_analysis.py'),
            'scoring_sha256': digest(METHOD), 'selection': {'source_run_id': SOURCE, 'source_inputs': digests,
                   'source_receipt_sha256': receipt['receipt_sha256'], 'method': METHOD},
            'required_artifact_roles': source['plan']['analysis']['required_artifact_roles']}}
    validate_plan(plan)
    save(OUTPUT / 'protocol.json', plan)
    preflight = archive.preflight(plan)
    save(OUTPUT / 'preflight.json', preflight)
    if not any(row['run_id'] == SOURCE and 'same_acquisition_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('formal preflight did not recognize native acquisition reuse')
    if any('same_analysis_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('exact analysis already exists')
    reg = archive.start(preflight, RUN, 'analysis_only',
                        '复用已见 32 属的原场与投影，新增同折 G/U 及乘积分项、跨层代数组合与误差归因。无新增模型前向。', SOURCE)
    assert reg['id'] == RUN and reg['state'] == 'running'
    save(OUTPUT / 'registration.json', reg)
    print('Source archive and all original fields verified. Analysis-only registered.', flush=True)
    print([(x['query'], x['total']) for x in history], flush=True)


if __name__ == '__main__':
    main()
