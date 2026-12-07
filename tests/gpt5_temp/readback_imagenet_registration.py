import json
import sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest
D = ROOT / 'tests/gpt5/result/imagenet_attribute_source_audit_v1'
plan = json.loads((D / 'protocol.json').read_text(encoding='utf-8'))
run_id = 'imagenet-attr-source-' + digest(plan)[:16]
client = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
try:
    value = client.request('/runs?q=' + run_id + '&limit=60')
    save(D / 'registration.json', value)
    print(json.dumps({'run_id': run_id, 'total': value.get('total'), 'items': [
        {'id': x.get('id'), 'state': x.get('state'), 'decision': x.get('decision')}
        for x in value.get('items', [])
    ]}))
except Exception as exc:
    print(json.dumps({'run_id': run_id, 'state': 'readback_failed', 'error': str(exc)}))
