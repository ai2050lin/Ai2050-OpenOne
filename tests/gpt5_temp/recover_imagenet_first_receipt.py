import json
import sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
D = ROOT / 'tests/gpt5/result/imagenet_attribute_source_audit_v1'
registration = json.loads((D / 'registration.json').read_text(encoding='utf-8'))
client = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
run_id = registration['id']
first_sha = 'b2f3d58d0d3c99cfa78428893db1ff4c9b4cc8ca82ee2477faa0df4b7bf3631f'
first = client.request(f'/runs/{run_id}/receipt?verify=true&receipt_sha={first_sha}')
history = client.request(f'/runs/{run_id}/revisions')
save(D / 'initial-incomplete-receipt.json', first)
save(D / 'revisions.json', history)
print(json.dumps({'initial_archive_state': first.get('archive_state'),
                  'initial_missing_core_roles': first.get('missing_core_roles'),
                  'initial_readback_verified': first.get('readback_verified'),
                  'revision_count': len(history.get('items', [])),
                  'revision_manifest_sha': [x.get('manifest_sha') for x in history.get('items', [])]}))
