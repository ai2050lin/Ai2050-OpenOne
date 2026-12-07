import json
import sys
import urllib.parse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
D = ROOT / 'tests/gpt5/result/nei_object_color_access_audit_v1'
D.mkdir(parents=True, exist_ok=True)
queries = [
    ('method', 'nei-object-color-mask-pixel-distribution.v1'),
    ('q', 'NIH NEI Object Colors Statistics object info foreground mask color distribution'),
]
try:
    c = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
    out = {}
    for field, term in queries:
        x = c.request('/runs?' + field + '=' + urllib.parse.quote(term) + '&limit=40')
        out[term] = {'total': x.get('total'), 'runs': [
            {'id': i.get('id'), 'title': i.get('plan', {}).get('title'), 'state': i.get('state')}
            for i in x.get('items', [])]}
    out['state'] = 'query_succeeded'
except Exception as e:
    out = {'state': 'connection_failed', 'error': type(e).__name__, 'message': str(e)}
save(D / 'centre-dedup.json', out)
print(json.dumps(out, ensure_ascii=False))
