"""Find existing component tests and pin the previously archived green and gray candidates."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save

out = checked_dir(ROOT / 'tests/gpt5/result/real_object_color_shared_units_v1',
                  8 * 2**20, operation='真实物体绿灰共享与各自单元的档案检索')
server = Client(token_file=Path(sys.argv[1]))
parent = 'routine-run-7tfvu44i-1795708025384067000'
queries = [
    ('runs', {'method': 'real-object-color-shared-exclusive-units.v1'}),
    ('runs', {'method': 'real-object-color-conditioned-paths.v1'}),
    ('runs', {'q': '共享单元'}), ('runs', {'q': '绿灰'}),
    ('history', {'q': '绿灰'}), ('history', {'q': '颜色共享'}),
    ('history', {'q': '共享神经元'}),
]
matches = []
for endpoint, query in queries:
    reply = server.request('/' + endpoint + '?' + urlencode(query | {'limit': 60}))
    matches.append(dict(endpoint=endpoint, query=query, total=reply['total'],
                        items=[{'id': row['id'], 'title': row.get('title') or row.get('plan', {}).get('title'),
                                'state': row.get('state')} for row in reply['items']]))
save(out / 'center-history.json', dict(time=datetime.now().astimezone().isoformat(), matches=matches))
receipt = server.request('/runs/' + parent + '/receipt?verify=true')
assert receipt['readback_verified']
source = next(a for a in receipt['artifacts'] if a['name'] == 'frozen-candidates.json')
url = server.base + '/api/test-archive/objects/' + source['sha256']
with server.http.open(Request(url, headers=server.auth), timeout=45) as response:
    data = response.read(source['size'] + 1)
assert len(data) == source['size'] and source['sha256'] == hashlib.sha256(data).hexdigest()
frozen = json.loads(data)
green, gray = (set(frozen[k]['units']) for k in ('green', 'gray'))
groups = {'shared': sorted(green & gray), 'green_only': sorted(green - gray), 'gray_only': sorted(gray - green)}
assert [len(v) for v in groups.values()] == [12, 20, 20]
save(out / 'archived-group-members.json', dict(source=parent, receipt_sha256=receipt['receipt_sha256'],
     source_file_sha256=source['sha256'], model='Qwen3-14B', layer=39, group_ids=groups,
     status='Candidate inventory only. A formal study, new families, matched controls and causal validation remain pending.'))
print([(row['query'],row['total']) for row in matches], flush=True)
