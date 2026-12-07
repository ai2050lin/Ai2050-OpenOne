import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save

D = ROOT / 'tests/gpt5/result/vicomte_source_audit_v1'
D.mkdir(parents=True, exist_ok=True)
terms = [
    ('method', 'vicomte-grounded-color-distribution-dedup.v1'),
    ('q', 'ViComTe Visual Genome color subject distribution 355'),
    ('q', 'Visual Genome new unseen color families dedup Qwen14'),
]
try:
    client = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
    out = {}
    for field, term in terms:
        data = client.request('/runs?' + field + '=' + urllib.parse.quote(term) + '&limit=60')
        out[term] = {
            'total': data.get('total'),
            'runs': [{'id': x.get('id'), 'title': x.get('plan', {}).get('title'),
                      'state': x.get('state')} for x in data.get('items', [])],
        }
    out['state'] = 'query_succeeded'
except Exception as exc:
    out = {'state': 'connection_failed', 'error': type(exc).__name__, 'details': str(exc)}
save(D / 'centre-dedup.json', out)
print(json.dumps(out, ensure_ascii=False))
