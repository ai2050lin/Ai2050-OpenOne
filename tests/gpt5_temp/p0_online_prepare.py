"""Prepare a private 1.0.54 P0 rehearsal on the already trusted formal-center node."""
from datetime import datetime
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from deploy.research_ingest_bundle import NoRedirect
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest, file_sha

ORIGIN = 'https://server.ai2050.com'
ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / 'tests/gpt5/result/center-1.0.54-p0-online'
SOURCE = ROOT / 'tests/gpt5/result/c022_goodfire_paired_frame_rank_audit_v1'
TITLE = '1.0.54 P0 闭门验收 · 已核验档案复算'
HTTP = build_opener(NoRedirect())


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def request(path, method='GET', body=None, token=''):
    headers = {'Cache-Control': 'no-cache', 'Content-Type': 'application/json'}
    if token:
        headers['X-Node-Token'] = token
    data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode() if body is not None else None
    req = Request(ORIGIN + path, data=data, headers=headers, method=method)
    try:
        with HTTP.open(req, timeout=20) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read(64 * 1024))
        finally:
            exc.close()


def checked(path, status=200, **kwargs):
    actual, result = request(path, **kwargs)
    if actual != status:
        raise ValueError(f'HTTP {actual} at {path}; expected {status}')
    return result


def save(report):
    report['checked_at'] = datetime.now().astimezone().isoformat(timespec='minutes')
    target = checked_dir(RESULT_DIR, 2**20, operation='正式闭门验收记录') / 'private-preflight.json'
    temporary = target.with_suffix('.next')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(target)


def require_closed():
    health = checked('/api/health')
    config = checked('/api/platform/config')
    state = checked('/api/fleet/state')
    if health.get('version') != '1.0.54' or config.get('version') != '1.0.54':
        raise ValueError('正式中心版本与计划不同')
    if state.get('external_participation') is not False:
        raise ValueError('正式中心外部参与未确认关闭')
    return {'health_version': health['version'], 'config_version': config['version'],
            'external_participation': state['external_participation'],
            'data_dir_in_release': health['data_dir_in_release']}


def confirmed_source():
    receipt = read(SOURCE / 'server-receipt.json')
    expected = receipt['receipt_sha256']
    payload = {k: v for k, v in receipt.items() if k not in ('readback_verified', 'receipt_sha256')}
    assert receipt['archive_state'] == 'server_verified' and receipt['readback_verified'] and digest(payload) == expected
    case_file = SOURCE / 'case_results.json'
    entry = next(row for row in receipt['artifacts'] if row['role'] == 'case_results' and row['name'] == case_file.name)
    assert entry['availability'] == 'uploaded' and file_sha(case_file) == entry['sha256']
    records = read(case_file)
    row = next(row for row in records if row['layers']['B39']['field_minus_museum']['P_BF16'] > 0)
    earlier = row['layers']['B39']['museum']['P_BF16']
    later = row['layers']['B39']['field']['P_BF16']
    assert later - earlier == row['layers']['B39']['field_minus_museum']['P_BF16']
    return {'run_id': receipt['run_id'], 'receipt_sha': expected, 'case_id': 'family:' + row['family_id'],
            'field': 'layers.B39.field.P_BF16', 'subtract_field': 'layers.B39.museum.P_BF16',
            'operation': 'difference', 'tolerance': 1e-12}, [later, earlier]


def prepare():
    report_path = RESULT_DIR / 'private-preflight.json'
    report = read(report_path) if report_path.is_file() else {}
    report.update({'origin': ORIGIN, 'public_state': require_closed()})
    save(report)
    try:
        credential = read(Path(os.environ['AI2050_HOME']) / 'node_service/node_credentials.json')
        assert credential['server'].rstrip('/') == ORIGIN and credential['node_token']
        token = credential['node_token']
        node = checked('/api/nodes/me', token=token)
        tasks = checked('/api/fleet/tasks?kind=analysis&limit=300', token=token)['tasks']
        existing = [t for t in tasks if t['title'] == TITLE and t.get('status') != 'cancelled']
        if len(existing) > 1:
            raise ValueError('存在多个同名正式验收任务，请先人工去重')
        rule, values = confirmed_source()
        contract = {'hypothesis': 'P0 工程验收：复算同一档案中的冻结数值字段',
                    'prediction': '由已核验的原始字段复算乘积差，可与现有逐家族记录对齐',
                    'pass_criteria': '使用同一版本档案和字段，按预设容差回查一致的数值和收件回执',
                    'fail_criteria': '同一档案与字段的复算结果不一致，或无法回查回执',
                    'archive_runs': [rule['run_id']], 'archive_recompute': rule}
        report['source'] = {key: rule[key] for key in ('run_id', 'receipt_sha', 'case_id')}
        report['trusted_node'] = node['node'].get('node_id') if isinstance(node.get('node'), dict) else node.get('node_id')
        if not existing:
            planner_id = report.get('planner_seat')
            if not planner_id:
                planner = checked('/api/fleet/seats', 201, method='POST', token=token,
                                  body={'label': '1.0.54 P0 闭门规划', 'role': 'planner', 'provider': 'operator'})
                planner_id = report['planner_seat'] = planner['seat_id']
                save(report)
            require_closed()
            task = checked('/api/fleet/tasks', 201, method='POST', token=token,
                           body={'kind': 'analysis', 'title': TITLE, 'phase': 'P0-1.0.54-closed',
                                 'seat_id': planner_id, 'contract': contract})
        else:
            task = existing[0]
        report['private_task'] = {k: task[k] for k in ('task_id', 'contract_id', 'status')}
        save(report)
        assert request('/api/fleet/tasks/' + task['task_id'])[0] == 404
        report['anonymous_task_detail'] = 404
        analyst_id = report.get('analyst_seat')
        if not analyst_id:
            analyst = checked('/api/fleet/seats', 201, method='POST', token=token,
                              body={'label': '1.0.54 P0 闭门分析', 'role': 'analyst', 'provider': 'operator'})
            analyst_id = report['analyst_seat'] = analyst['seat_id']
            save(report)
        path = '/api/fleet/tasks/' + task['task_id'] + '/input?' + urlencode({'seat_id': analyst_id})
        packet = checked(path, token=token)
        assert packet['input'] == {'operation': 'difference', 'values': values}
        report['frozen_input_rechecked'] = True
        task_url = '/api/fleet/tasks/' + task['task_id']
        if task['status'] == 'open':
            require_closed()
            lease = checked(task_url + '/claim', method='POST', token=token, body={'seat_id': analyst_id})
            report['lease'] = {'lease_id': lease['lease_id'], 'claimed_until': lease['lease_until']}
            report['private_task']['status'] = 'claimed'
            save(report)
        if report['private_task']['status'] == 'claimed' and report.get('lease'):
            renewed = checked(task_url + '/heartbeat', method='PUT', token=token,
                              body={'seat_id': analyst_id, 'lease_id': report['lease']['lease_id']})
            assert renewed['lease_id'] == report['lease']['lease_id']
            assert renewed['lease_until'] > report['lease']['claimed_until']
            report['lease']['renewed_until'] = renewed['lease_until']
            report['lease']['renewed_until_local'] = datetime.fromtimestamp(
                renewed['lease_until']).astimezone().isoformat(timespec='minutes')
        report['authenticated_work_remaining'] = ['attach_archive_and_read_back', 'submit_and_read_back_receipt',
                                                  'independent_recompute', 'redteam_adjudication']
        report['public_state'] = require_closed()
        save(report)
        print(json.dumps({'task_id': task['task_id'], 'status': report['private_task']['status'],
                          'lease_renewed': 'renewed_until' in report.get('lease', {}),
                          'frozen_input_rechecked': True, 'external_participation': False}, ensure_ascii=False),
              flush=True)
    except Exception as exc:
        report['last_error'] = str(exc)
        save(report)
        raise


if __name__ == '__main__':
    prepare()
