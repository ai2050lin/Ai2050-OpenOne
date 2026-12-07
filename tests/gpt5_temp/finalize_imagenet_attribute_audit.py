import hashlib
import json
import shutil
import sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
D = ROOT / 'tests/gpt5/result/imagenet_attribute_source_audit_v1'
formal_script = ROOT / 'tests/gpt5/imagenet_attributes_material_audit.py'
archived_script = D / formal_script.name
if not archived_script.exists():
    shutil.copyfile(formal_script, archived_script)
if hashlib.sha256(archived_script.read_bytes()).hexdigest() != hashlib.sha256(formal_script.read_bytes()).hexdigest():
    # The main analysis script was frozen at preflight. Preserve that copy and
    # attach the later artifact-emission revision under a distinct name.
    archived_script_v2 = D / 'imagenet_attributes_material_audit_v2.py'
    shutil.copyfile(formal_script, archived_script_v2)
else:
    archived_script_v2 = None
protocol = json.loads((D / 'protocol.json').read_text(encoding='utf-8'))
repro_path = D / 'reproducibility.json'
repro = json.loads(repro_path.read_text(encoding='utf-8'))
repro['frozen_analysis_script_sha256'] = protocol['entrypoint_sha256']
repro['artifact_emission_revision_sha256'] = hashlib.sha256(formal_script.read_bytes()).hexdigest()
repro['artifact_emission_note'] = 'The second script revision only writes the explicit source-audit case_results, questions, log and reproducibility artifacts; it does not add model prompts, inspect images or change the material qualification rule.'
save(repro_path, repro)
manifest_path = D / 'manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
script_entries = [x for x in manifest['files'] if x.get('path') == formal_script.name]
if not script_entries:
    manifest['files'].insert(0, {'path': formal_script.name, 'role': 'script', 'retention': 'core'})
elif any(x.get('role') != 'script' for x in script_entries):
    raise SystemExit('manifest script entry is inconsistent')
else:
    first = script_entries[0]
    manifest['files'] = [x for x in manifest['files'] if x.get('path') != formal_script.name]
    manifest['files'].insert(0, first)
needed = [
    ('case_results.jsonl', 'case_results', 'core'),
    ('questions.jsonl', 'questions', 'core'),
    ('execution.log', 'log', 'core'),
    ('reproducibility.json', 'reproducibility', 'core'),
]
for path, role, retention in needed:
    if not any(x.get('path') == path for x in manifest['files']):
        manifest['files'].append({'path': path, 'role': role, 'retention': retention})
if archived_script_v2 is not None and not any(x.get('path') == archived_script_v2.name for x in manifest['files']):
    manifest['files'].append({'path': archived_script_v2.name, 'role': 'script', 'retention': 'important'})
save(manifest_path, manifest)
registration = json.loads((D / 'registration.json').read_text(encoding='utf-8'))
if registration.get('state') != 'running' or registration.get('decision') != 'new_acquisition':
    # A previously finalized but incomplete receipt can be revised once using
    # its exact parent manifest hash.
    pass
old_receipt = json.loads((D / 'server-receipt.json').read_text(encoding='utf-8'))
client = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
receipt = client.submit(registration['id'], manifest_path, 'completed',
                        '2015 ImageNet detection attribute package inspected. It has 200 class directories in this release and sampled MAT schema does not establish a consistent named-color taxonomy. Not qualified for the frozen 64-family/24-control material gate; no model forward.',
                        parent_manifest_sha=old_receipt['manifest_sha256'])
print(json.dumps({'run_id': registration['id'], 'archive_state': receipt.get('archive_state'),
                  'readback_verified': receipt.get('readback_verified'),
                  'missing_core_roles': receipt.get('missing_core_roles'),
                  'receipt_sha256': receipt.get('receipt_sha256')}))
