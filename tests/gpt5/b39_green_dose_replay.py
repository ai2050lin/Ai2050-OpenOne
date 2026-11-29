"""Check the B39 dose audit against its two archive receipts and native 3D fields."""
import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/glm5'), str(ROOT)]
from deploy.test_archive_client import save
from phase3113_replay import VerifiedRuns, bind, read, serve, workspace

OUT = ROOT/'tests/gpt5/result/b39_green_dose_audit_v1'
SOURCE = OUT.parent/'routine-work/run-xo7oqc02'


def verify(entry, close):
    directory = Path(close['path'])
    cases = [json.loads(line) for line in (directory/'case_results.jsonl').read_bytes().splitlines()]
    source = {q['case_id']: q for q in map(json.loads, (SOURCE/'questions.jsonl').read_bytes().splitlines())}
    exposures = 0
    for number, case in enumerate(cases, 1):
        key, index = case['case_id'], case['native_row']
        doc = workspace.manifest(entry['id'], 'private', case_id=key)
        audit = doc['study']['doseAudit']
        assert doc['text'] == source[key]['prompt'] and doc['caseId'] == key
        assert doc['study']['receiver'] == entry['location'] and audit['receipt'] == close['receipt']
        assert audit['arms'] == case['arms'] and audit['run'] == close['run']
        assert doc['rows'][0]['position'] == case['position'] and doc['rows'][0]['tokenId'] == case['token_id']
        with np.load(SOURCE/case['source_file']) as clean:
            assert clean['case_ids'][index] == key
            residual = clean['r'][index]
        with np.load(SOURCE/case['source_file'].replace('clean-', 'write-', 1)) as edited:
            assert edited['case_ids'][index] == key
            for arm, details in audit['arms'].items():
                w = details['energy']['worst']
                dst, src = w['index'], w['source_index']
                assert residual[dst] == w['residual'] and src == (dst - 137) % len(residual)
                packet = workspace.observation_block(entry['id'], 'private', 39, 'control_'+arm, case_id=key)
                assert packet['caseId'] == key and packet['position'] == case['position'] and packet['tokenId'] == case['token_id']
                observed = np.frombuffer(base64.b64decode(packet['fields']['residual_intervention']), '<f4')
                np.testing.assert_array_equal(observed, edited['control_'+arm][index])
                assert w['actual'] == observed[dst] and w['ideal'] == (-1 if dst % 2 else 1) * edited[arm][index, src]
                exposures += 1
        if number % 32 == 0:
            print(f'3D 原题核对 {number}/{len(cases)}', flush=True)
    assert len(cases) == len(source) == 256 and exposures == 768
    save(OUT/'3d-readback.json', dict(cases=len(cases), arms=exposures, receipt=close['receipt'],
                                      source=entry['run'], run=entry['analysisRun']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--serve', type=int)
    args = parser.parse_args()
    entry = next(e for e in read(workspace.SEED/'catalog.json')['archives'] if e['id']=='phase3133-green-dose')
    close = read(OUT/'closeout.json')
    assert entry['analysisRun'] == close['run'] and entry['run'] == close['source'] and close['state'] == 'completed'
    inputs = [(key, entry['title'], path, entry['caseId'], entry['location'])
              for key,path in [(entry['id'], SOURCE), ('dose-analysis', close['path'])]]
    runs = VerifiedRuns(inputs, phase=3133)
    runs.entries = {entry['id']: entry}
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
    else:
        verify(entry,close)
