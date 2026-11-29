"""Register the new CPU analysis of the verified C022 Goodfire capture."""

from urllib.parse import urlencode

from preflight_c022_lockbox_v3 import EXECUTION, approved_plan
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


SOURCE = 'c022-private-v3-goodfire-a-pread-retry'
RUN = 'c022-goodfire-b20-residual-directions-a1'
RAW = EXECUTION / 'goodfire-a-pread-retry'
OUTPUT = ROOT / 'tests/gpt5/result/c022_goodfire_b20_residual_a1'
METHOD = {
    'seed': 20261129, 'alphas': {'nuisance': 1, 'linear_kernel': 1, 'coordinate_regression': 1},
    'fold': 'leave-one-genus-out; all fit and selection within the remaining nineteen',
    'endpoints': ['B20 last-input residual', 'B39/U5605 native signed up-gate product'],
    'predictors': ['original token length + B20 RMS', 'surface text + RMS', 'surface text + RMS + centered RMS',
                   'length RMS and text adjusted linear direction', 'one fold-selected normalized coordinate',
                   'eight fold-selected normalized coordinates'],
    'diagnostics': ['Spearman and MAE on identical held folds', 'baseline vs directions vs signed coordinates',
                    'fold-local target permutation with full coordinate selection',
                    'twenty fixed random one-dimensional projections', 'fold-coordinate stability and target leakage checks'],
    'scope': 'discovery only; no unseen families captured; no causal interpretation',
}


def main():
    approved_plan()
    checked_dir(OUTPUT, 128 * 2**20, operation='Goodfire B20 原场复用分析')
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    archive = Client(CENTER, token_file=TOKEN_FILE)
    path = '/runs/' + SOURCE
    source = archive.request(path)
    receipt = archive.request(path + '/receipt?verify=true')
    assert source['state'] == 'completed' and receipt['archive_state'] == 'server_verified' and receipt['readback_verified']
    assert receipt['receipt_sha256'] == read(RAW / 'server-receipt.json')['receipt_sha256']
    index = {row['name']: row['sha256'] for row in receipt['artifacts']}
    required = ['questions.json', 'case_results.json', 'conclusion.json', 'protocol.json',
                'native-batch-0.npz', 'native-batch-1.npz', 'native-batch-2.npz']
    files = {name: file_sha(RAW / name) for name in required}
    if any(index.get(name) != value for name, value in files.items()):
        raise ValueError('original field hashes differ from the verified private archive')

    terms = [('runs', {'target': 'B39/U5605'}), ('runs', {'q': 'U5605'}), ('runs', {'q': 'B20 RMS'}),
             ('runs', {'q': '残差方向'}), ('history', {'q': 'U5605'}), ('history', {'q': 'B20 RMS'}),
             ('history', {'q': '残差方向'})]
    lookup = []
    for route, query in terms:
        response = archive.request('/' + route + '?' + urlencode({**query, 'limit': 100}))
        records = response.get('items', response.get('records', response.get('runs', [])))
        reduced = [{'id': item.get('id', item.get('record_id')), 'title': item.get('title', item.get('plan', {}).get('title')),
                    'state': item.get('state')} for item in records]
        lookup.append({'endpoint': route, 'query': query, 'total': response['total'], 'records': reduced})
    save(OUTPUT / 'center-query.private.json', {'lookup': lookup, 'source_run_id': SOURCE,
                                               'external_participation': False})

    analysis_code = ROOT / 'tests/gpt5/c022_b20_residual_analysis.py'
    plan = source['plan'] | {'title': 'C022 Goodfire B20 原生残差方向与坐标的发现集复用分析',
        'objective': '判明 B20 RMS 压缩丢失的信息是否能帮助预测 B39/U5605 的原生读数',
        'principle': '固定两个原生边界，在相同的留一属切分中比较长度、范数、方向和少量坐标',
        'hypothesis': 'B20 残差的方向比整体长度携带更多关于 B39/U5605 的排序信息',
        'alternatives': '两层的弱关联来自题面身份、长度、单折偶然值或高维选坐标的偏差',
        'criteria': '零新增前向。分折记录训练和留出，报告秩相关、绝对误差、随机方向、选择空模型和反例；仅作探索。',
        'analysis': {'method_version': 'c022-b20-residual-a1', 'code_sha256': file_sha(analysis_code),
                     'selection': {'scope': 'private-archive-analysis-only', 'source_run_id': SOURCE,
                                   'source_receipt_sha256': receipt['receipt_sha256'], 'source_artifacts_sha256': files,
                                   'method': METHOD}, 'scoring_sha256': digest(METHOD),
                     'required_artifact_roles': source['plan']['analysis']['required_artifact_roles']}}
    validate_plan(plan)
    save(OUTPUT / 'protocol.json', plan)
    preflight = archive.preflight(plan)
    save(OUTPUT / 'preflight.json', preflight)
    if not any(row['run_id'] == SOURCE and 'same_acquisition_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('source reuse missing from official preflight')
    if any('same_analysis_key' in row['reasons'] for row in preflight['matches']):
        raise ValueError('exact analysis already recorded; use its receipt')
    registration = archive.start(preflight, RUN, 'analysis_only',
        '复用重采归档原场，新增在同一留出折上对残差整体强度、方向和原生坐标的公平比较。无新增模型前向。', SOURCE)
    assert registration['id'] == RUN and registration['state'] == 'running'
    save(OUTPUT / 'registration.json', registration)
    print('Registered analysis_only. Private source hashes verified. No new forward.', flush=True)
    for row in lookup:
        print(row['endpoint'], row['query'], row['total'], flush=True)


if __name__ == '__main__':
    main()
