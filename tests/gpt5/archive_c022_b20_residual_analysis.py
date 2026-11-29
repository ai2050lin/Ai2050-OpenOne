"""Archive the completed C022 CPU reanalysis and read back the protected receipt."""

import shutil

from c022_b20_residual_preflight import OUTPUT, RAW, RUN
from verify_c022_center_online import CENTER, ROOT, TOKEN_FILE, Center, check_center
from deploy.test_archive_client import Client, save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import file_sha


def main():
    result = read(OUTPUT / 'conclusion.json')
    assert result['new_model_forwards'] == 0 and result['n'] == 20
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    archive = Client(CENTER, token_file=TOKEN_FILE)
    plan = read(OUTPUT / 'protocol.json')
    source = ROOT / 'tests/gpt5/c022_b20_residual_analysis.py'
    assert file_sha(source) == plan['analysis']['code_sha256']
    shutil.copyfile(source, OUTPUT / source.name)
    shutil.copyfile(RAW / 'questions.json', OUTPUT / 'questions.json')
    save(OUTPUT / 'reproducibility.json', {'source_run_id': result['source_run_id'],
         'source_receipt_sha256': result['source_receipt_sha256'], 'source_native_roles': 'reuse existing verified CAS objects',
         'launch': 'import module, coerce module.__file__ to pathlib.Path, call main',
         'launch_failure': 'The initial CLI failed before calculations on a str/pathlib type check; unchanged code ran using Path.'})
    roles = {source.name: 'script', 'questions.json': 'questions', 'case_results.json': 'case_results',
             'protocol.json': 'protocol', 'conclusion.json': 'results', 'analysis.log': 'log',
             'analysis-launch-failure.log': 'log', 'reproducibility.json': 'reproducibility',
             'center-query.private.json': 'reproducibility', 'preflight.json': 'reproducibility',
             'diagnostics.npz': 'native_field'}
    manifest = OUTPUT / 'archive-files.json'
    save(manifest, {'schema': 'research_test_files.v1', 'files': [
        {'path': name, 'role': role, 'retention': 'important' if role == 'native_field' else 'core'}
        for name, role in roles.items()]})
    receipt = archive.submit(RUN, manifest, 'completed', '20 个已见属的 B20 RMS、方向及坐标探索性复用分析，零新增前向。')
    assert receipt['archive_state'] == 'server_verified' and receipt['readback_verified'] is True
    assert all(file_sha(OUTPUT / item['name']) == item['sha256'] for item in receipt['artifacts'])
    center.request('/api/test-archive/runs/' + RUN, public=True, expected=401)
    protected = next(item['sha256'] for item in receipt['artifacts'] if item['name'] == 'diagnostics.npz')
    center.request('/api/test-archive/objects/' + protected, public=True, expected=401)
    assert center.request('/api/fleet/state', public=True)['external_participation'] is False
    save(OUTPUT / 'authority-readback.json', {'state': 'server_verified', 'archive_receipt_sha256': receipt['receipt_sha256'],
         'private_result_and_object_statuses': [401, 401], 'external_participation': False})
    print('Private analysis-only archive verified:', receipt['receipt_sha256'], flush=True)


if __name__ == '__main__':
    main()
