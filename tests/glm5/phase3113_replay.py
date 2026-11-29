"""Verify, catalog and optionally serve the Phase 3113 native fields on loopback."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy import workspace_service as workspace
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha

RESULT = ROOT / 'tests/glm5/result'
OUT = RESULT / 'phase3113-replay'
RUNS = (
    ('phase3113-color-source', '红蓝选源与 B36 接续', 'color_source_receiver_14b_v1/run-storage/scratch/routine/run-uypg3pio',
     'csr-heldout_frame-query_swap-021-1', {'layer': 27, 'module': 'attn', 'index': 36}),
    ('phase3113-binding-relay', '档案与现场选源的双读路', 'scope_binding_relay_v2/run-storage-v2.1/scratch/routine/run-zmurx23t',
     'discovery-000-110', {'layer': 16, 'module': 'hs', 'index': 0}),
)


def read(path):
    return json.loads(path.read_bytes())


class VerifiedRuns:
    def __init__(self, studies=RUNS, phase=3113):
        self.entries, self.records, self.objects = {}, {}, {}
        for identity, title, relative, case, location in studies:
            directory = RESULT / relative
            plan, receipt = (read(directory / name) for name in ('protocol.json', 'server-receipt.json'))
            if not (receipt['archive_state'] == 'server_verified' and receipt['readback_verified']
                    and receipt['plan_sha256'] == digest(plan)):
                raise ValueError('研究归档未验证或材料版本不符')
            run = receipt['run_id']
            self.records[run] = {'id': run, 'plan': plan, 'receipt': receipt, 'state': 'completed',
                                 'archive_state': 'server_verified', 'plan_sha': digest(plan)}
            for item in receipt['artifacts']:
                path = directory / item['name']
                if path.stat().st_size != item['size'] or file_sha(path) != item['sha256']:
                    raise ValueError('归档内容与回执不同')
                self.objects[item['sha256']] = path
            self.entries[identity] = {'id': identity, 'title': title, 'phase': phase, 'run': run,
                                      'snapshot': plan['acquisition']['model_snapshot'], 'visibility': 'private',
                                      'presentation': 'native_study', 'caseId': case, 'location': location}
        self.models = [model for model in read(workspace.SEED / 'catalog.json')['models']
                       if model['model_snapshot'] in {entry['snapshot'] for entry in self.entries.values()}]

    def get(self, run):
        return self.records[run]

    def download(self, sha):
        return self.objects[sha]


def bind(runs):
    workspace.archive = lambda: runs
    workspace.models = lambda: runs.models
    workspace.registry = lambda key, **kwargs: {key: (OUT, value) for key, value in runs.entries.items()} if key == 'archives' else {}


def archive_path(entry):
    loc = entry['location']
    return '/?' + urlencode({'wb': 1, 'lens': 'spatial', 'view': 'graph', 'gview': 'structure',
        'snapshot': entry['snapshot'], 'observeMode': 'archive', 'observeArchive': entry['id'],
        'sblock': loc['layer'], 'smodule': loc['module'], 'sindex': loc['index'], 'observeOverview': '0'})


def verify(runs):
    counts = {}
    for identity, entry in runs.entries.items():
        index = workspace.manifest(identity, 'private')
        case_ids = index['study']['cases']
        counts[identity] = len(case_ids)
        for case_id in case_ids:
            one = workspace.manifest(identity, 'private', case_id=case_id)
            assert one['caseId'] == case_id
            assert one['rows'][0]['position'] >= 0
        for row in index['rows']:
            for block in row['blocks']:
                field = workspace.observation_block(identity, 'private', int(block), row['key'], case_id=entry['caseId'])
                assert field['caseId'] == entry['caseId'] and field['tokenId'] == row['tokenId']
        try:
            workspace.manifest(identity, 'private', case_id='case-not-observed')
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('缺测原题必须返回无')
    print(json.dumps(counts), flush=True)


def serve(runs, port):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT / 'frontend/dist'), **kwargs)

        def send_data(self, data, status=200, content_type='application/json; charset=utf-8'):
            payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            url = urlsplit(self.path)
            route = url.path
            base = '/api/research/workspace'
            account = {'role': 'admin', 'username': 'local-replay', 'display_name': '本机只读回放'}
            if self.headers.get('Host') != f'127.0.0.1:{port}':
                self.send_error(403)
            elif route == '/' and not url.query:
                self.send_response(302)
                self.send_header('Location', archive_path(next(iter(runs.entries.values()))))
                self.end_headers()
            elif route == '/':
                bootstrap = (
                    '<script>localStorage.setItem("ai2050-session:"+location.origin,"local-readonly");'
                    'localStorage.setItem("ai2050-user:"+location.origin,'
                    f'JSON.stringify({json.dumps(account)}));</script>'
                )
                page = (ROOT / 'frontend/dist/index.html').read_text(encoding='utf-8').replace('<head>', '<head>'+bootstrap, 1)
                self.send_data(page.encode(), content_type='text/html; charset=utf-8')
            elif route == '/api/auth/status':
                self.send_data({'user': account, 'logged_in': True})
            elif route == '/api/health':
                self.send_data({'service': 'ai2050-native-study-local-replay', 'read_only': True})
            elif route == '/api/platform/config':
                self.send_data({'name': 'AI2050 本机只读回放', 'read_only': True})
            elif route == base+'/catalog':
                self.send_data({'schema': 'workspace_catalog.v1', 'models': runs.models, 'archives': [],
                                'resources': []})
            elif route == base+'/private/catalog':
                self.send_data({'schema': 'workspace_private_catalog.v1', 'archives': list(runs.entries.values())})
            elif route.startswith(base+'/private/archives/'):
                identity, *options = route.removeprefix(base+'/private/archives/').split('/')
                query = parse_qs(url.query)
                case = query.get('case', [''])[0]
                try:
                    if not options:
                        self.send_data(workspace.manifest(identity, 'private', case_id=case))
                    elif len(options) == 2 and options[0] == 'blocks':
                        self.send_data(workspace.observation_block(identity, 'private', int(options[1]),
                                       query.get('row', [''])[0], case_id=case))
                    else:
                        raise FileNotFoundError
                except (KeyError, ValueError, OSError):
                    self.send_data({'detail': '此原题、条件或对象没有原场'}, 404)
            elif route == '/api/test-archive/runs':
                self.send_data({'total': len(runs.records), 'items': list(runs.records.values())})
            elif route.startswith('/api/test-archive/objects/'):
                path = runs.objects.get(route.rsplit('/', 1)[-1])
                if path and path.name == 'case_results.jsonl':
                    self.send_data(path.read_bytes(), content_type='application/jsonl; charset=utf-8')
                else:
                    self.send_data({'detail': '本机回放只提供逐题结果'}, 404)
            elif route.startswith('/api/'):
                self.send_data({'detail': '此本机只读回放未提供该接口'}, 404)
            else:
                super().do_GET()

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        phase = next(iter(runs.entries.values()))['phase']
        print(f'Phase {phase} verified local playback http://127.0.0.1:{port}', flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', type=int, metavar='PORT')
    args = parser.parse_args()
    checked_dir(OUT, operation='Phase 3113 回放产物')
    runs = VerifiedRuns()
    bind(runs)
    if args.serve:
        serve(runs, args.serve)
    else:
        verify(runs)
        save(OUT / 'private-catalog.json', {'schema': 'workspace_publication.v1',
                                           'archives': list(runs.entries.values())})


if __name__ == '__main__':
    main()
