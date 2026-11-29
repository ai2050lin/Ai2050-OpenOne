"""Audit the 40-block Qwen3-14B atlas and export a native-address index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

RESULTS = ROOT / 'tests/gpt5/result'
WORK = RESULTS / 'qwen14_goodfire_early_v2'
OLD = ROOT / 'tests/glm5/result'
SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
WIDTH, DIM = 17408, 5120


def read(path):
    return json.loads(path.read_bytes())


def describe(path, *, hashed=False):
    row = {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size}
    if hashed:
        row['sha256'] = file_sha(path)
    return row


def verify_array(path, shape):
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    if values.shape != shape or values.dtype != np.uint16:
        raise ValueError(f'Unexpected native array: {path}')
    return describe(path)


def audit_layer(directory, block):
    profile_path = directory / f'B{block}-profile.json'
    profile = read(profile_path)
    if (profile['model_snapshot'], profile['block'], profile['width']) != (SNAPSHOT, block, WIDTH):
        raise ValueError(f'Profile identity mismatch at B{block}')
    cues_path = directory / f'B{block}-cues.json'
    cues = read(cues_path)
    if len(cues['units']) != WIDTH or any(row['unit'] != i for i, row in enumerate(cues['units'])):
        raise ValueError(f'Incomplete candidate records at B{block}')
    if any(row.get('semantic_confirmed') for row in cues['units']):
        raise ValueError(f'Unexpected semantic promotion at B{block}')
    files = {
        'profile': describe(profile_path, hashed=True),
        'candidate_contexts': describe(cues_path, hashed=True),
    }
    for field in ('G', 'V', 'A'):
        metrics = profile['fields'][field]
        if any(len(metrics[k]) != WIDTH or not np.isfinite(metrics[k]).all() for k in ('mean', 'std', 'min', 'max')):
            raise ValueError(f'Invalid {field} statistics at B{block}')
        for split in ('discovery', 'confirm', 'holdout'):
            for sign in ('positive', 'negative'):
                indexes = np.asarray(metrics[split][f'{sign}_indices'])
                if indexes.shape != (WIDTH, 4) or indexes.min() < 0 or indexes.max() >= 8192:
                    raise ValueError(f'Invalid {field} extreme indexes at B{block}')
        files[field] = verify_array(directory / f'B{block}-{field}.npy', (1024, 8, WIDTH))
    for field, dims in [('gate', (WIDTH, DIM)), ('up', (WIDTH, DIM)), ('down', (DIM, WIDTH))]:
        files[f'W_{field}'] = verify_array(directory / f'B{block}-W-{field}.npy', dims)
    for field in ('input', 'output'):
        files[field] = verify_array(directory / f'B{block}-{field}.npy', (1024, 8, DIM))
    readout = directory / f'B{block}-readout.json'
    values = read(readout)
    if any(len(values[k]) != WIDTH for k in ('positive_ids', 'negative_ids', 'positive_values', 'negative_values')):
        raise ValueError(f'Missing parameter readout at B{block}')
    files['readout'] = describe(readout, hashed=True)
    return {'block': block, 'units': WIDTH, 'run_id': profile['run_id'], 'files': files}


def audit():
    registration = read(WORK / 'desktop-registration.json')
    run = RESULTS / 'routine-work' / registration['id']
    conclusion = read(run / 'conclusion.json')
    review = read(RESULTS / 'routine' / registration['id'] / 'review.json')
    collection = read(run / 'collection.json')
    replay = read(run / 'native-replay.json')
    case_rows = [json.loads(line) for line in (run/'case_results.jsonl').read_bytes().splitlines()]
    questions = [json.loads(line) for line in (WORK/'questions.jsonl').read_bytes().splitlines()]
    position = conclusion['positions'][-1]
    scored = len(questions) == len(case_rows) and all(
        (case['case_id'], case['split'], case['position'], case['answer_ids'], case['correct']) ==
        (question['case_id'], question['split'], position, [question['tokens'][position+1]],
         case['output_id'] == question['tokens'][position+1])
        for question, case in zip(questions, case_rows, strict=True)
    )
    if (conclusion['model_snapshot'] != SNAPSHOT or conclusion['run_id'] != registration['id'] or
            review['returncode'] != 0 or collection['documents'] != 1024 or
            len(collection['replay']) != 4*18 or
            not all(row['product_bitwise'] and row['output_relative_L2'] <= .02 for row in collection['replay']) or
            not conclusion['technical_gate'] or not np.isfinite(replay['relative_L2']) or replay['relative_L2'] > .02 or
            not scored or len({row['case_id'] for row in case_rows}) != 1024 or len(case_rows) != 1024):
        raise ValueError('New run failed the frozen census or acceptance checks')
    sources = [(range(18), run),
               (range(18, 29), OLD/'goodfire_middle_20261113_v2/qwen14'),
               (range(29, 36), OLD/'qwen14_mlp_atlas_v1'),
               (range(36, 40), OLD/'qwen14_mlp_b28_b39_v2')]
    rows = []
    start = time.monotonic()
    for blocks, directory in sources:
        for block in blocks:
            rows.append(audit_layer(directory, block))
            elapsed = time.monotonic() - start
            count = len(rows)
            print(f'Atlas audit {count}/40 · B{block} · elapsed {elapsed:.1f}s · ETA {elapsed/count*(40-count):.1f}s', flush=True)
    manifest = read(run / 'archive-files.json')
    targets = [run / item['path'] for item in manifest['files']]
    if len(set(targets)) != len(targets) or any(not target.resolve().is_relative_to(run) for target in targets):
        raise ValueError('Invalid or duplicate path in the archive list')
    archived = []
    for i, target in enumerate(targets, 1):
        archived.append(describe(target, hashed=True))
        if i % 10 == 0:
            print(f'Archive local readback {i}/{len(targets)}', flush=True)
    result = {'schema':'qwen14_native_mlp_atlas_index.v1', 'model_snapshot':SNAPSHOT,
              'run_id':registration['id'], 'blocks':rows, 'native_units':40*WIDTH,
              'added_native_units':18*WIDTH, 'reused_native_units':22*WIDTH,
              'original_archive_state': review['archive_state'],
              'scope':'Native long-context observations, prediction screening and parameter readouts; layer records retain source run identity.',
              'new_run_replay':replay, 'new_run_case_counts':{
                  'documents': len(case_rows), 'matched_corpus_next_token':sum(row['correct'] for row in case_rows),
              }, 'archive_files':archived}
    save(WORK / 'atlas-index.json', result)
    print(f'Completed local atlas readback, {result["native_units"]} addresses', flush=True)


def inspect_unit(address):
    match = re.fullmatch(r'B(\d+)/U(\d+)', address.upper())
    if not match:
        raise ValueError('Use a native address such as B0/U0')
    block, unit = map(int, match.groups())
    if not (0 <= block < 40 and 0 <= unit < WIDTH):
        raise ValueError('Address outside Qwen3-14B atlas')
    atlas = read(WORK/'atlas-index.json')
    entry = atlas['blocks'][block]
    profile = read(ROOT/entry['files']['profile']['path'])
    cue = read(ROOT/entry['files']['candidate_contexts']['path'])['units'][unit]
    values = read(ROOT/entry['files']['readout']['path'])
    print(json.dumps({
        'address': f'B{block}/U{unit}', 'snapshot':atlas['model_snapshot'], 'run_id':entry['run_id'],
        'GVA': {key:{metric: profile['fields'][key][metric][unit] for metric in ('mean','std','min','max')}
                for key in ('G','V','A')},
        'polarity_fractions':profile['sign_regime_fractions'][unit], 'contexts':cue,
        'readout':{key:values[key][unit] for key in ('positive_ids','negative_ids','positive_values','negative_values')},
        'files':entry['files'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', help='native address, for example B0/U0')
    args = parser.parse_args()
    inspect_unit(args.unit) if args.unit else audit()
