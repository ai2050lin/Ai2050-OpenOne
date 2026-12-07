import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save

target = ROOT / 'tests/gpt5/result/imagenet_attribute_source_audit_v1'
target.mkdir(parents=True, exist_ok=True)
client = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
terms = [
    ('method', 'imagenet-attributes-per-image-color-control-capacity.v1'),
    ('q', 'ImageNet object attributes color human labels 384 synsets'),
    ('q', 'ImageNet Attributes per-image color and shape labels'),
]
out = {}
try:
    for field, term in terms:
        data = client.request('/runs?' + field + '=' + urllib.parse.quote(term) + '&limit=60')
        out[term] = {
            'total': data.get('total'),
            'runs': [{'id': x.get('id'), 'title': x.get('plan', {}).get('title'), 'state': x.get('state')}
                     for x in data.get('items', [])],
        }
    out['state'] = 'query_succeeded'
except Exception as exc:
    out = {'state': 'connection_failed', 'error': type(exc).__name__, 'details': str(exc)}
save(target / 'centre-dedup.json', out)
print(json.dumps(out))
