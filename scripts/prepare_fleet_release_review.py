"""Check closed-centre acceptance inputs and attach reviewed single-case replay views."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Center:
    def __init__(self, origin, token_file):
        parts = urlsplit(origin)
        if (parts.username or parts.password or parts.path not in ('', '/') or parts.query or parts.fragment
                or not parts.hostname or (parts.scheme != 'https' and not
                   (parts.scheme == 'http' and parts.hostname in ('127.0.0.1', 'localhost', '::1')))):
            raise ValueError('请输入受信 HTTPS 中心地址，或本机隔离中心地址')
        self.origin = origin.rstrip('/')
        token = token_file.read_text(encoding='utf-8-sig').strip() if token_file else os.environ.get('AI2050_RESEARCH_ADMIN_TOKEN', '').strip()
        session = os.environ.get('AI2050_RESEARCH_SESSION', '').strip()
        if not (token or session):
            raise ValueError('需要受控管理员令牌文件或工作台会话环境变量')
        self.auth = {'X-Admin-Token': token} if token else {'Authorization': 'Bearer ' + session}
        self.http = build_opener(NoRedirect())

    def request(self, path, data=None, *, method=None, public=False, raw=False, expected=200):
        body = data if raw or data is None else json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        headers = {} if public else self.auth.copy()
        if body is not None:
            headers['Content-Type'] = 'application/octet-stream' if raw else 'application/json'
        request = Request(self.origin + path, data=body, headers=headers, method=method)
        try:
            with self.http.open(request, timeout=180) as response:
                if response.status != expected:
                    raise ValueError(f'{path.split("?")[0]} 返回 HTTP {response.status}')
                return response.read() if raw and body is None else json.load(response)
        except HTTPError as exc:
            if exc.code == expected:
                return None
            raise ValueError(f'{path.split("?")[0]} 返回 HTTP {exc.code}') from None


def check_center(center, version):
    health = center.request('/api/health', public=True)
    if (health.get('service') != 'ai2050-center' or health.get('version') != version
            or health.get('data_dir_in_release') is not False):
        raise ValueError('正式中心版本或数据目录未过门')
    for endpoint in ('state', 'live/state', 'open'):
        public = center.request('/api/fleet/' + endpoint, public=True)
        if public.get('external_participation') is not False:
            raise ValueError('外部参与未确认关闭')
        allowed = {'task_id', 'kind', 'status', 'contract_id', 'domain', 'title', 'goal', 'method', 'novelty', 'result', 'limits'}
        if any(not isinstance(card, dict) or set(card) - allowed for card in public.get('tasks', [])):
            raise ValueError('公开任务字段超出白名单')
    for path in ('/api/fleet/heldout', '/api/fleet/live/review'):
        center.request(path, public=True, expected=401)
    center.request('/api/fleet/live/review')


def inspect_card(center, card, directory):
    local = directory / card['replay_file']
    if local.resolve().parent != directory:
        raise ValueError('回放文件路径越界')
    replay = local.read_bytes()
    if hashlib.sha256(replay).hexdigest() != card['replay_sha256']:
        raise ValueError('本地回放对象哈希失配')
    path = '/api/test-archive/runs/' + quote(card['run_id'], safe='')
    run = center.request(path)
    receipt = center.request(path + '/receipt?verify=true')
    if (receipt.get('archive_state') != 'server_verified' or receipt.get('readback_verified') is not True
            or receipt.get('plan_sha256') != card['plan_sha256']
            or run.get('plan', {}).get('acquisition', {}).get('model_snapshot') != card['model_snapshot']
            or run.get('receipt', {}).get('receipt_sha256') != receipt['receipt_sha256']):
        raise ValueError('原档案未核实或正在修订，停止附加回放')
    by_name = {item['name']: item for item in receipt['artifacts'] if item['availability'] == 'uploaded'}
    if any(by_name.get(name, {}).get('sha256') != value for name, value in card['source_artifacts'].items()):
        raise ValueError('正式档案的逐题或原场产物与本地复验材料不一致')
    return replay, path, run, receipt


def attach_replay(center, card, inspected):
    replay, archive_path, run, receipt = inspected
    name, sha = card['replay_file'], card['replay_sha256']
    existing = next((item for item in receipt['artifacts'] if item['name'] == name), None)
    if existing:
        if existing.get('sha256') != sha or existing.get('availability') != 'uploaded' or existing.get('role') != 'derived':
            raise ValueError('档案已有同名回放，版本不一致')
        return receipt
    uploading = center.request('/api/test-archive/uploads', {'sha256': sha, 'size': len(replay)})
    if not uploading['available']:
        upload = '/api/test-archive/uploads/' + quote(uploading['upload_id'], safe='')
        offset = uploading['offset']
        while offset < len(replay):
            data = replay[offset:offset + uploading['chunk_bytes']]
            updated = center.request(upload + f'?offset={offset}', data, method='PUT', raw=True)
            if updated['offset'] != offset + len(data):
                raise ValueError('回放上传进度回执不一致')
            offset = updated['offset']
        center.request(upload + '/finish', {}, method='POST')
    item = {'name': name, 'role': 'derived', 'sha256': sha, 'size': len(replay), 'retention': 'reuse', 'availability': 'uploaded'}
    final = dict(run['final'], artifacts=receipt['artifacts'] + [item])
    center.request(archive_path + '/revisions', {'parent_manifest_sha256': receipt['manifest_sha256'], 'final': final})
    updated = center.request(archive_path + '/receipt?verify=true')
    if updated['readback_verified'] is not True or item not in updated['artifacts']:
        raise ValueError('附加后的新档案回执无法核实')
    return updated


def attach_task(center, card, receipt):
    key = card['review_key']
    contract = {'hypothesis': '参与层能读回同一道历史原题的 token、部件和原值',
                'prediction': '回放与原档案索引和 BF16 数值一致',
                'pass_criteria': '核对版本、原题、token、部件、原值、缺测及权限',
                'fail_criteria': '任一同题定位、原值或权限不一致',
                'claim_scope': 'engineering', 'archive_runs': [card['run_id']]}
    matching = [task for task in center.request('/api/fleet/tasks?limit=500')['tasks']
                if (task.get('spec') or {}).get('release_review_key') == key]
    if len(matching) > 1 or (matching and matching[0]['contract'] != contract):
        raise ValueError('发现冲突的验收卡，请检查已有记录')
    task = matching[0] if matching else center.request('/api/fleet/tasks', {
        'kind': 'analysis', 'title': card['title'], 'contract': contract,
        'spec': {'release_review_key': key, 'novelty': '复用已归档原值，核对正式部署后的权限和回放。'}}, expected=201)
    task_path = '/api/fleet/tasks/' + quote(task['task_id'], safe='')
    old = next((item for item in task.get('evidence', []) if item['run_id'] == card['run_id']
                and item['case_id'] == card['case_id']), None)
    if old and old['replay_name'] != card['replay_file']:
        raise ValueError('验收卡已绑定另一回放版本')
    if not old:
        task = center.request(task_path + '/archive', {'run_id': card['run_id'], 'case_id': card['case_id'],
                              'receipt_sha': receipt['receipt_sha256'], 'replay_name': card['replay_file']})
    link = next(item for item in task['evidence'] if item['run_id'] == card['run_id'] and item['case_id'] == card['case_id'])
    center.request(task_path, public=True, expected=404)
    center.request(link['replay_url'], public=True, expected=401)
    replay = center.request(link['replay_url'], raw=True)
    if card['case_id'].encode() not in replay:
        raise ValueError('管理员回放未返回预期原题')
    return task['task_id']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--center', default='https://server.ai2050.com')
    parser.add_argument('--token-file', type=Path)
    parser.add_argument('--prepare', action='store_true', help='附加已核对回放并登记私有验收卡')
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / 'cards.json').read_text(encoding='utf-8'))
    try:
        center = Center(args.center, args.token_file)
        check_center(center, manifest['version'])
        inspected = [(card, inspect_card(center, card, directory)) for card in manifest['cards']]
        for card, reference in inspected:
            if args.prepare:
                updated = attach_replay(center, card, reference)
                task_id = attach_task(center, card, updated)
                print(f'{card["title"]} · 私有验收卡 {task_id}', flush=True)
            else:
                print(f'{card["title"]} · 原档案已核实 {card["run_id"]}', flush=True)
        print('外部参与关闭。浏览器、私有锁箱和真实 Work Unit 回执按升级说明继续复验。', flush=True)
    except (KeyError, OSError, StopIteration, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
