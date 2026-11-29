"""Loopback-only, read-only preview of the real verified B36 case pair."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy import workspace_service as workspace
from deploy.workspace_color_replay import read_pair_arm
from shared.dist_protocol.test_archive import digest

RESULT = ROOT / 'tests/glm5/result/color_atlas_mlp_causal_14b_v2'
RUN_DIR = RESULT / 'run-storage/scratch/routine/run-wf0sthcy'
PORT = 5146


def load(path):
    return json.loads(path.read_bytes())


receipt = load(RUN_DIR / 'server-receipt.json')
plan = load(RUN_DIR / 'protocol.json')
entries = {row['id']: row for row in load(RESULT / 'intervention-pair-private-catalog.json')['archives']}
if (receipt['archive_state'] != 'server_verified' or not receipt['readback_verified']
        or receipt['plan_sha256'] != digest(plan)
        or any(item['run'] != receipt['run_id'] for item in entries.values())):
    raise RuntimeError('本地材料没有匹配的正式中心回执')

snapshot = plan['acquisition']['model_snapshot']
model = next(item for item in load(ROOT / 'deploy/workspace_data/catalog.json')['models']
             if item['model_snapshot'] == snapshot)
objects = {item['sha256']: RUN_DIR / item['name'] for item in receipt['artifacts']
           if item['availability'] == 'uploaded'}


class VerifiedFiles:
    def download(self, sha):
        return objects[sha]


record = {'plan': plan, 'receipt': receipt}


def local_observation(identity, visibility, revision='', selection=None):
    return read_pair_arm(VerifiedFiles(), record, entries[identity], model, selection)


workspace.observation = local_observation
first = next(iter(entries.values()))
start = '/?' + urlencode({'wb': 1, 'lens': 'spatial', 'view': 'graph', 'gview': 'structure',
                           'snapshot': snapshot, 'observeMode': 'archive',
                           'observeArchive': first['id'], 'observeArchiveRow': 'query',
                           'observePlugin': 'mlp', 'observeTab': 'plugin', 'observeOverview': 0,
                           'sblock': 37, 'smodule': 'mlp', 'sindex': 1526})
workspace.manifest(first['id'], 'public')


class ReplayHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / 'frontend/dist'), **kwargs)

    def send_json(self, body, code=200):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        route = url.path
        if route == '/' and not url.query:
            self.send_response(302)
            self.send_header('Location', start)
            self.end_headers()
        elif route in ('/api/health', '/api/v1/health'):
            self.send_json({'service': 'ai2050-b36-local-replay', 'version': 'local-replay', 'read_only': True})
        elif route == '/api/platform/config':
            self.send_json({'name': 'AI2050 本机原场回放'})
        elif route == '/api/auth/status':
            self.send_json({'user': None})
        elif route == '/api/research/workspace/catalog':
            self.send_json({'schema': 'workspace_catalog.v1', 'models': [model], 'resources': [],
                            'archives': [{**workspace.public_entry(row), 'visibility': 'public'} for row in entries.values()]})
        elif route.startswith('/api/research/workspace/archives/'):
            parts = route.removeprefix('/api/research/workspace/archives/').split('/')
            try:
                if len(parts) == 1:
                    self.send_json(workspace.manifest(parts[0], 'public'))
                elif len(parts) == 3 and parts[1] == 'blocks':
                    row = parse_qs(url.query).get('row', ['query'])[0]
                    self.send_json(workspace.observation_block(parts[0], 'public', int(parts[2]), row))
                else:
                    self.send_json({'detail': '本机回放未提供该路径'}, 404)
            except (KeyError, ValueError, OSError):
                self.send_json({'detail': '本机回放未提供该原场切片'}, 404)
        elif route.startswith('/api/'):
            self.send_json({'detail': '本机回放仅提供这两道题'}, 404)
        else:
            super().do_GET()


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1', PORT), ReplayHandler) as server:
        print(f'Verified local pair {receipt["run_id"]} at http://127.0.0.1:{PORT}', flush=True)
        server.serve_forever()
