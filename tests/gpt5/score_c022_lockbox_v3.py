"""Register and score the first frozen submission for a completed private C022 box."""

import argparse
from math import isclose
from urllib.parse import quote

from preflight_c022_lockbox_v3 import EXECUTION, MATERIALS, NODE_CREDENTIALS, approved_plan
from verify_c022_center_online import CENTER, TOKEN_FILE, Center, check_center
from compile_fleet_lockbox_v2 import compile_record
from deploy.test_archive_client import Client, save
from deploy.fleet_checker import SCHEMA_EXECUTABLE, content_id, score_program
from deploy.node_agent import http_json
from run_c022_discovery_online import read, read_trust
from shared.dist_protocol.test_archive import file_sha


def score(lane):
    approved_plan()
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, '1.0.53')
    archive = Client(CENTER, token_file=TOKEN_FILE)
    folder = EXECUTION / (lane + '-b')
    stage = read(folder / 'stage-status.json')
    if stage['archive_status'] != 'completed':
        raise ValueError('the locked stage did not complete')
    run_id = stage['run_id']
    run = archive.request('/runs/' + run_id)
    verified = archive.request('/runs/' + run_id + '/receipt?verify=true')
    if not verified['readback_verified'] or verified['receipt_sha256'] != run['receipt']['receipt_sha256']:
        raise ValueError('official private archive readback differs')
    for filename in ('prereg.json', 'calibration.json', 'native-lockbox-capture.json'):
        if not any(a['name'] == filename and a['sha256'] == file_sha(folder / filename) for a in verified['artifacts']):
            raise ValueError('preregistered local inputs differ from the verified archive')
    box = compile_record(read(MATERIALS / (lane + '.intake.json')), MATERIALS / (lane + '.items.json'),
                         folder / 'native-lockbox-capture.json', run, folder / 'prereg.json')
    program = read(folder / 'calibration.json')['program']
    local_score = score_program(program, box)
    prior_score = read(folder / 'conclusion.json')
    if local_score['passed'] != prior_score['prediction_gate_passed'] or local_score['score'] != prior_score['spearman']:
        raise ValueError('the compiled private box score differs from pre-upload calculation')

    box_path = '/api/fleet/heldout/' + quote(box['heldout_set'], safe='')
    center.request(box_path, public=True, expected=401)
    meta = center.request('/api/fleet/heldout', box, expected=201)
    if meta != center.request(box_path) or meta['evidence_sha'] != content_id('HS-', box):
        raise ValueError('server box identity differs from the locally compiled record')
    save(folder / 'heldout-official-metadata.json', meta)
    template = {'kind': 'interpretation', 'title': f'C022 v3 {lane} · 私有首次检验',
                'spec': {'private_c022_lockbox_run': run_id, 'archive_receipt': verified['receipt_sha256']},
                'contract': {'hypothesis': '冻结的上游程序能对留出属的原生读出排序',
                             'prediction': '秩相关达到冻结门同时超过最强对照',
                             'pass_criteria': '完整 48 题，Spearman 过冻结分数门',
                             'fail_criteria': '秩相关低于冻结门或程序退化',
                             'heldout_set': meta['heldout_set'], 'heldout_version': meta['evidence_sha']}}
    tasks = [row for row in center.request('/api/fleet/tasks?kind=interpretation&limit=500')['tasks']
             if row['spec'].get('private_c022_lockbox_run') == run_id]
    if len(tasks) > 1:
        raise ValueError('duplicate private interpretation cards for the locked archive')
    task = tasks[0] if tasks else center.request('/api/fleet/tasks', template, expected=201)
    path = '/api/fleet/tasks/' + task['task_id']
    center.request(path, public=True, expected=404)
    if task['status'] == 'open':
        creds = read(NODE_CREDENTIALS)
        assert creds['server'].rstrip('/') == CENTER and creds['node_id'] == 'NODE-9391'
        read_trust(creds)
        token = creds['node_token']
        _, seat = http_json(CENTER + '/api/fleet/seats', 'POST', {
            'role': 'analyst', 'label': 'C022 私有复算', 'provider': 'AI2050 trusted node', 'model': 'Qwen3-14B',
            'prompt_version': 'c022-v3'}, token=token)
        claim = {'seat_id': seat['seat_id']}
        http_json(CENTER + path + '/claim', 'POST', claim, token=token)
        submission = claim | {'status': 'done', 'result': {'test': {'schema': SCHEMA_EXECUTABLE,
                      'program': program, 'explanation': '沿用发现集冻结的 token 数及 B20 最后输入位残差 RMS 的岭回归。'}}}
        save(folder / 'submission-intent.json', {'task_id': task['task_id'], 'program_sha': content_id('PG-', program)})
        _, receipt = http_json(CENTER + path + '/complete', 'POST', submission, token=token)
        assert receipt['receipt'] == 'received'
        save(folder / 'first-submission-receipt.json', receipt)
    elif task['status'] != 'done':
        raise ValueError('existing card is claimed or closed; inspect the first attempt without resubmitting')
    result = center.request(path)['result']
    evaluated = center.request('/api/fleet/claims/' + result['claim_id'])
    assert evaluated['evidence_sha'] == meta['evidence_sha'] and evaluated['payload']['program'] == program
    obtained = evaluated['score']
    for key, expected in local_score.items():
        actual = obtained[key]
        if type(expected) is float:
            assert isclose(expected, actual, abs_tol=1e-12)
        else:
            assert actual == expected
    center.request('/api/fleet/claims/' + result['claim_id'], public=True, expected=401)
    native = next(a for a in verified['artifacts'] if a['name'] == 'native-lockbox-capture.json')
    center.request('/api/test-archive/objects/' + native['sha256'], public=True, expected=401)
    assert center.request('/api/fleet/state', public=True)['external_participation'] is False
    final = {'lane': lane, 'task_id': task['task_id'], 'evaluation_id': result['evaluation_id'],
             'claim_id': result['claim_id'], 'private_archive_sha256': verified['receipt_sha256'],
             'lockbox_evidence_sha': meta['evidence_sha'], 'server_score': obtained,
             'behaviour_gate_passed': prior_score['behaviour_gate_passed'], 'private_readback_verified': True}
    save(folder / 'first-score-readback.json', final)
    print(final, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', choices=('goodfire', 'colour-memory'))
    score(parser.parse_args().lane)
