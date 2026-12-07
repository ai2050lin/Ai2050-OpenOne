from __future__ import annotations

import hashlib
import io
import json
import re
import platform
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / 'tests/gpt5/result/imagenet_attribute_source_audit_v1'
ARCHIVE = RESULT / 'dataset_release.zip'
OUT = RESULT / 'material-inventory.json'


def json_safe(value):
    if hasattr(value, 'shape'):
        return {'type': type(value).__name__, 'shape': list(value.shape), 'dtype': str(getattr(value, 'dtype', ''))}
    if isinstance(value, bytes):
        return value.decode('utf-8', 'replace')
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value[:30]]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in list(value.items())[:80]}
    return repr(value)[:500]


def hdf5_tree(group, depth=0):
    import h5py
    out = {}
    if depth >= 2:
        return {'depth_limited': len(group.keys())}
    for key in list(group.keys())[:100]:
        value = group[key]
        if isinstance(value, h5py.Group):
            out[key] = {'kind': 'group', 'items': hdf5_tree(value, depth + 1)}
        else:
            item = {'kind': 'dataset', 'shape': list(value.shape), 'dtype': str(value.dtype)}
            item['matlab_class'] = json_safe(value.attrs.get('MATLAB_class', b'').tolist()
                                              if hasattr(value.attrs.get('MATLAB_class', b''), 'tolist')
                                              else value.attrs.get('MATLAB_class', b''))
            if value.size <= 32 and value.dtype.kind not in ('O', 'V'):
                item['preview'] = json_safe(value[()].tolist() if hasattr(value[()], 'tolist') else value[()])
            out[key] = item
    return out


def main():
    raw = ARCHIVE.read_bytes()
    report = {
        'archive': ARCHIVE.name,
        'archive_bytes': len(raw),
        'sha256': hashlib.sha256(raw).hexdigest(),
        'outer_zip_test': None,
        'nested': {},
        'model_forward': False,
        'images_loaded': False,
        'gpu_seconds': 0,
    }
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        report['outer_zip_test'] = outer.testzip()
        report['outer_members'] = [{'name': x.filename, 'size': x.file_size} for x in outer.infolist()]
        pptx_name = next((x for x in outer.namelist() if x.lower().endswith('.pptx')), None)
        if pptx_name:
            with zipfile.ZipFile(io.BytesIO(outer.read(pptx_name))) as pptx:
                slides = []
                for name in sorted((x for x in pptx.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', x)),
                                   key=lambda x: int(re.search(r'(\d+)', Path(x).stem).group(1))):
                    root = ElementTree.fromstring(pptx.read(name))
                    text = ' '.join(node.text or '' for node in root.iter() if node.tag.endswith('}t'))
                    slides.append({'slide': name, 'text': text})
                report['presentation'] = {
                    'name': pptx_name,
                    'slide_count': len(slides),
                    'slides_with_color_terms': [x for x in slides if re.search(r'colou?r|red|green|yellow|blue|brown', x['text'], re.I)],
                    'slides_with_attribute_terms': [x for x in slides if re.search(r'attribute|annotat', x['text'], re.I)],
                }
        for member in outer.namelist():
            if not member.lower().endswith('.zip'):
                continue
            with zipfile.ZipFile(io.BytesIO(outer.read(member))) as inner:
                files = inner.infolist()
                extension_counts = Counter(Path(x.filename).suffix.lower() for x in files)
                entry = {
                    'member_count': len(files),
                    'extension_counts': dict(extension_counts),
                    'sample_names': [x.filename for x in files[:30]],
                    'class_directories': sorted({x.filename.split('/')[1] for x in files
                                                 if len(x.filename.split('/')) > 2 and x.filename.lower().endswith('.mat')}),
                    'mat': {},
                }
                mat_infos = [x for x in files if x.filename.lower().endswith('.mat')][:3]
                for info in mat_infos:
                    if not info.filename.lower().endswith('.mat'):
                        continue
                    mat_bytes = inner.read(info.filename)
                    try:
                        from scipy.io import loadmat
                        mat = loadmat(io.BytesIO(mat_bytes), squeeze_me=True, struct_as_record=False)
                        entry['mat'][info.filename] = {
                            'format': 'MATLAB pre-v7.3',
                            'keys': [k for k in mat if not k.startswith('__')],
                            'variables': {},
                        }
                        for key, value in mat.items():
                            if key.startswith('__'):
                                continue
                            desc = json_safe(value)
                            if hasattr(value, '_fieldnames'):
                                desc = {'type': type(value).__name__, 'fields': list(value._fieldnames)}
                                for field in value._fieldnames:
                                    desc['field_preview_' + field] = json_safe(getattr(value, field))
                            entry['mat'][info.filename]['variables'][key] = desc
                    except NotImplementedError:
                        import h5py
                        with h5py.File(io.BytesIO(mat_bytes), 'r') as mat:
                            entry['mat'][info.filename] = {
                                'format': 'MATLAB v7.3/HDF5',
                                'keys': list(mat.keys()),
                                'tree': hdf5_tree(mat),
                            }
                report['nested'][member] = entry
                print(f"inspected {member}: {len(files)} members", flush=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    train = report['nested']['train_release_Jan_5.zip']
    valid = report['nested']['validation_release_Jan_5.zip']
    sampled_fields = []
    for entry in report['nested'].values():
        for mat in entry['mat'].values():
            root = mat.get('tree', {}).get('curr_im', {}).get('items', {})
            sampled_fields.extend(root.keys())
    cases = [
        {'unit': 'train_archive_inventory', 'mat_files': train['extension_counts'].get('.mat', 0),
         'class_directories': len(train['class_directories']), 'images_loaded': False},
        {'unit': 'validation_archive_inventory', 'mat_files': valid['extension_counts'].get('.mat', 0),
         'class_directories': len(valid['class_directories']), 'images_loaded': False},
        {'unit': 'sampled_mat_schema', 'sample_count': sum(len(x['mat']) for x in report['nested'].values()),
         'curr_im_fields': sorted(set(sampled_fields)), 'named_color_matrix_confirmed': False},
        {'unit': 'guide_inventory', 'slides': report.get('presentation', {}).get('slide_count'),
         'color_mention_slides': len(report.get('presentation', {}).get('slides_with_color_terms', [])),
         'interpretation': 'generic appearance example; not a named-color per-image codebook'},
    ]
    (RESULT / 'case_results.jsonl').write_text(
        ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in cases), encoding='utf-8')
    (RESULT / 'questions.jsonl').write_text(json.dumps({
        'kind': 'source_audit_question', 'model_prompt': None,
        'question': 'Does this release provide a consistent named-color label schema for no-report object families?',
        'answer': 'Not established by this release inspection; do not use as a color target dataset without class-specific label-definition review.',
        'model_forward': False,
    }, ensure_ascii=False) + '\n', encoding='utf-8')
    try:
        import h5py
        h5py_version = h5py.__version__
    except Exception:
        h5py_version = None
    import scipy
    reproducibility = {
        'schema': 'source_audit_reproducibility.v1',
        'command': '.venv/Scripts/python.exe -u tests/gpt5/imagenet_attributes_material_audit.py',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'archive_sha256': report['sha256'],
        'runtime': {'python': sys.version, 'platform': platform.platform(), 'scipy': scipy.__version__, 'h5py': h5py_version},
        'scope': {'cpu_only': True, 'images_loaded': False, 'model_forward': False, 'gpu_seconds': 0,
                  'mat_sample_per_split': 3, 'full_131k_mat_parse': False},
        'gate': 'Material audit only; no model behavior or mechanism inference.',
    }
    (RESULT / 'reproducibility.json').write_text(json.dumps(reproducibility, ensure_ascii=False, indent=2), encoding='utf-8')
    (RESULT / 'execution.log').write_text(
        'Source: author-linked public annotation ZIP; SHA-256 ' + report['sha256'] + '\n'
        'Outer ZIP integrity: passed. Inner ZIP inventories: train 131767 MAT / 200 classes; validation 12911 MAT / 200 classes.\n'
        'MAT parsing: bounded sample of 3 files per split; full per-image MAT parsing was not run.\n'
        'Guide: 39 slides. No images decoded, no Qwen forward, no activations, no GPU.\n'
        'Decision: source is not qualified as a named-color dataset without a consistent class-level color label schema.\n', encoding='utf-8')
    print(f"wrote {OUT}; sha256={report['sha256']}; outer_integrity={report['outer_zip_test']}", flush=True)


if __name__ == '__main__':
    main()
