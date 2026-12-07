import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

directory = ROOT / 'tests/gpt5/result/imagenet_attribute_source_audit_v1'
checked_dir(directory, 8_000_000, operation='ImageNet属性材料审计私有归档')
dedup = json.loads((directory / 'centre-dedup.json').read_text(encoding='utf-8'))
assert dedup.get('state') == 'query_succeeded'
key = 'imagenet-attributes-per-image-color-control-capacity.v1'
assert dedup[key]['total'] == 0
inventory = json.loads((directory / 'material-inventory.json').read_text(encoding='utf-8'))
source = json.loads((directory / 'source-audit.json').read_text(encoding='utf-8'))
base = json.loads((ROOT / 'tests/gpt5/result/within_class_color_v1/protocol.json').read_text(encoding='utf-8'))
plan = dict(base)
plan.update(
    title='ImageNet检测属性发布包与具名颜色标签适用性审计',
    objective='Audit the author-linked ImageNet Detection Attribute annotation release for named object-color labels and capacity as independent no-report color families. This is source material inspection only; no image decoding, Qwen forward, hidden-state capture, or intervention.',
    principle='Verify archive hash and integrity, count per-image MAT records and class directories, inspect the author guide and a bounded six-file sample of MAT struct fields, and compare these with the author page and paper. Do not infer a named-color taxonomy from generic mentions of appearance/color.',
    hypothesis='The 2015 detection attribute package might add image-level color and shape annotations at enough unseen family breadth to complement VisA.',
    alternatives='The downloaded package may be a different version/scope than the paper; class-specific attributes may not encode named colors; class overlap and attribute definitions may leave too few independent color controls.',
    criteria='A source qualifies only if its actual annotations give a consistent, auditable named-color schema and a synset list large enough to leave at least 64 unseen families and 24 same-class different-color controls after deduplication. This audit does not test model behavior or authorize any lockbox access.',
    family_ids=['imagenet-detection-attribute-release'],
    domains=['KN'],
)
plan['dataset'] = {
    'id': 'imagenet-detection-attribute-material-audit',
    'revision': 'author-linked dataset_release.zip; sha256=' + source['release_sha256'],
    'case_count': inventory['nested']['train_release_Jan_5.zip']['member_count'] + inventory['nested']['validation_release_Jan_5.zip']['member_count'],
    'content_sha256': file_sha(directory / 'material-inventory.json'),
    'split_manifest_sha256': digest({
        'archive_sha256': source['release_sha256'],
        'train_class_dirs': inventory['nested']['train_release_Jan_5.zip']['class_directories'],
        'validation_class_dirs': inventory['nested']['validation_release_Jan_5.zip']['class_directories'],
    }),
    'exposure': 'Public author-linked BSD 2-Clause research dataset package. Raw third-party ZIP is retained locally and not uploaded; archive hash, schema inventory, source URL, and audit script are archived privately.',
    'questions_file_sha256': file_sha(ROOT / 'tests/gpt5/result/real_object_color_atlas_v1/questions.jsonl'),
}
plan['entrypoint_sha256'] = file_sha(ROOT / 'tests/gpt5/imagenet_attributes_material_audit.py')
plan['acquisition'] = dict(plan['acquisition'])
plan['acquisition'].update(
    model_id='not used; material-source audit only',
    precision='not applicable',
    inputs_sha256=source['release_sha256'],
    code_sha256=file_sha(ROOT / 'tests/gpt5/imagenet_attributes_material_audit.py'),
    environment_sha256=digest({'python': sys.version, 'analysis': 'CPU; ZIP/HDF5 metadata; no images/model'}),
    seed=0,
    generation={'used': False, 'reason': 'No prompts or model generation in this source audit.'},
)
plan['acquisition']['capture'] = {
    'layers': ['none'],
    'readouts': ['none'],
    'boundary': 'No model forward; inspect archive metadata, guide text, and six sampled per-image MAT schemas only.',
    'targets': [],
}
plan['analysis'] = {
    'method_version': key,
    'selection': {
        'archive_sha256': source['release_sha256'],
        'train_mat_files': source['inspection']['train_per_image_mat_files'],
        'validation_mat_files': source['inspection']['validation_per_image_mat_files'],
        'class_directories': source['inspection']['train_class_directories'],
        'sampled_mat_files': source['inspection']['sampled_mat_files'],
        'named_color_schema_qualified': False,
        'model_forward': False,
        'behavior_or_prediction_gate': False,
    },
    'code_sha256': file_sha(ROOT / 'tests/gpt5/imagenet_attributes_material_audit.py'),
    'scoring_sha256': digest({'gate': 'named-color schema and family capacity required', 'result': 'not qualified'}),
    'required_artifact_roles': ['script', 'protocol', 'results', 'evidence'],
}
validate_plan(plan)
save(directory / 'protocol.json', plan)
client = Client(token_file=Path(r'D:\AI2050\ai2050-center-auth\admin_token'))
preflight = client.preflight(plan)
save(directory / 'preflight.json', preflight)
run_id = 'imagenet-attr-source-' + digest(plan)[:16]
registration = client.start(
    preflight, run_id, 'new_acquisition',
    'CPU audit of an author-linked public dataset release; no model forward, no images, and no lockbox access.',
)
save(directory / 'registration.json', registration)
manifest = {
    'schema': 'research_test_files.v1',
    'files': [
        {'path': 'imagenet_attributes_material_audit.py', 'role': 'script', 'retention': 'core'},
        {'path': 'protocol.json', 'role': 'protocol', 'retention': 'core'},
        {'path': 'material-inventory.json', 'role': 'results', 'retention': 'core'},
        {'path': 'source-audit.json', 'role': 'evidence', 'retention': 'important'},
        {'path': 'centre-dedup.json', 'role': 'evidence', 'retention': 'important'},
    ],
}
save(directory / 'manifest.json', manifest)
receipt = client.submit(run_id, directory / 'manifest.json', 'completed',
                        '2015 ImageNet detection attribute package inspected. It has 200 class directories in this release and sampled MAT schema does not establish a consistent named-color taxonomy. Not qualified for the frozen 64-family/24-control material gate; no model forward.')
print(json.dumps({'run_id': run_id, 'registration': registration.get('state'),
                  'archive_state': receipt.get('archive_state'),
                  'readback_verified': receipt.get('readback_verified'),
                  'missing_core_roles': receipt.get('missing_core_roles'),
                  'receipt_sha256': receipt.get('receipt_sha256')}, ensure_ascii=False))
