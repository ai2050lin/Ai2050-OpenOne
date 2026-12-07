"""Administrator CLI for task-card preflight and reviewed public Registry snapshots."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from deploy.research_ingest_bundle import endpoint, NoRedirect


def request(center, suffix, document, method):
    token = os.getenv('AI2050_RESEARCH_ADMIN_TOKEN') or os.getenv('AI2050_DIST_ADMIN_TOKEN')
    session = os.getenv('AI2050_RESEARCH_SESSION')
    if not token and not session:
        raise ValueError('请在受控环境中提供管理员令牌或已登录的管理员会话')
    headers = {'X-Admin-Token': token} if token else {'Authorization': f'Bearer {session}'}
    data = json.dumps(document, ensure_ascii=False, allow_nan=False).encode('utf-8')
    req = Request(endpoint(center) + '/api/fleet' + suffix, data=data,
                  headers={**headers, 'Content-Type': 'application/json'}, method=method)
    with build_opener(NoRedirect()).open(req, timeout=60) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--center', required=True)
    subs = parser.add_subparsers(dest='action', required=True)
    for name in ('preflight-cards', 'preview-registry', 'publish-registry'):
        command = subs.add_parser(name)
        command.add_argument('file', type=Path)
        if name == 'publish-registry':
            command.add_argument('--expected-sha', required=True)
            command.add_argument('--previous-sha', default='')
    args = parser.parse_args()
    try:
        document = json.loads(args.file.read_text(encoding='utf-8-sig'))
        if args.action == 'preflight-cards':
            reply = request(args.center, '/tasks/preflight', {'tasks': document} if isinstance(document, list) else document, 'POST')
        elif args.action == 'preview-registry':
            reply = request(args.center, '/registry/preflight', document, 'POST')
        else:
            reply = request(args.center, '/registry', {'snapshot': document, 'expected_sha': args.expected_sha,
                                                       'previous_sha': args.previous_sha}, 'PUT')
        print(json.dumps(reply, ensure_ascii=False, indent=2))
        return 0 if reply.get('ok', True) else 1
    except (OSError, ValueError, HTTPError, URLError) as exc:
        print(f'Fleet 请求失败（{getattr(exc, "code", type(exc).__name__)}）。请核对输入及中心权限。', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
