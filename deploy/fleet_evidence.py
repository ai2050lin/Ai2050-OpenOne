"""Verify fleet evidence against the protected test archive."""

import json

from fastapi import HTTPException

from deploy.test_archive_service import archive, call
from shared.dist_protocol.test_archive import file_sha


def verified_receipt(run_id: str, receipt_sha: str) -> dict:
    saved = call(lambda: archive().receipt(run_id, verify=True, receipt_sha=receipt_sha))
    if (saved['receipt_sha256'] != receipt_sha or saved['archive_state'] != 'server_verified'
            or not saved['readback_verified']):
        raise HTTPException(409, '档案回执不匹配、缺件或校验失败')
    return saved


def artifact(receipt: dict, name: str, role: str, max_size: int):
    item = next((entry for entry in receipt['artifacts'] if entry['name'] == name and entry['role'] == role
                 and entry['availability'] == 'uploaded' and 0 < entry['size'] <= max_size), None)
    if not item:
        raise HTTPException(422, '回执中没有符合要求的产物')
    path = call(lambda: archive().download(item['sha256']))
    if file_sha(path) != item['sha256']:
        raise HTTPException(409, '产物校验失败')
    return path


def case(receipt: dict, case_id: str) -> dict:
    source = next((entry for entry in receipt['artifacts'] if entry['role'] == 'case_results'
                   and entry['availability'] == 'uploaded'), None)
    if not source:
        raise HTTPException(422, '回执缺逐题结果')
    path = artifact(receipt, source['name'], 'case_results', 32 * 1024 * 1024)
    def matches(row):
        if not isinstance(row, dict):
            return False
        if row.get('case_id') == case_id:
            return True
        family = row.get('family_id')
        return not row.get('case_id') and isinstance(family, str) and case_id == 'family:' + family

    try:
        with path.open('rb') as reader:
            first = reader.read(4096).lstrip()[:1]
            reader.seek(0)
            if first == b'[':
                for row in json.load(reader):
                    if matches(row):
                        return dict(row, case_id=case_id)
            else:
                key = json.dumps(case_id.removeprefix('family:'), ensure_ascii=False).encode('utf-8')
                for line in reader:
                    if key in line:
                        row = json.loads(line)
                        if matches(row):
                            return dict(row, case_id=case_id)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise HTTPException(422, '逐题档案格式不合法') from exc
    raise HTTPException(404, '档案中没有该原题')


def replay(receipt: dict, row: dict, name: str) -> dict:
    path = artifact(receipt, name, 'derived', 256 * 1024)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, '原题回放格式不合法') from exc
    tokens = row.get('input_ids')
    if (not isinstance(data, dict) or data.get('schema') != 'fleet_case_replay.v1'
            or data.get('case_id') != row['case_id'] or data.get('token_ids') != tokens
            or not isinstance(tokens, list) or not 0 < len(tokens) <= 4096
            or not isinstance(data.get('points'), list) or len(data['points']) > 512
            or not isinstance(data.get('missing'), list) or any(not isinstance(v, str) for v in data['missing'])):
        raise HTTPException(422, '回放与同一档案原题的 token 不匹配')
    points = []
    for point in data['points']:
        if (not isinstance(point, dict) or type(point.get('position')) is not int
                or not 0 <= point['position'] < len(tokens) or point.get('token_id') != tokens[point['position']]
                or type(point.get('layer')) is not int or not 0 <= point['layer'] < 512
                or type(point.get('index')) is not int or not 0 <= point['index'] < 200_000
                or point.get('part') not in ('mlp', 'head', 'residual')
                or not isinstance(point.get('measure'), str) or len(point['measure']) > 80
                or type(point.get('value')) not in (int, float) or not -1e20 <= point['value'] <= 1e20):
            raise HTTPException(422, '回放坐标或原值不合法')
        points.append({key: point[key] for key in ('position', 'token_id', 'layer', 'index', 'part', 'measure', 'value')})
    return {'case_id': row['case_id'], 'token_ids': tokens, 'points': points, 'missing': data['missing'],
            'run_id': receipt['run_id'], 'receipt_sha': receipt['receipt_sha256'],
            'prompt': row.get('actual_input') or row.get('prompt') or '',
            'model_snapshot': archive().get(receipt['run_id'])['plan']['acquisition']['model_snapshot']}
