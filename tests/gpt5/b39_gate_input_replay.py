"""Check each archived case/position and each 5120-coordinate 3D measurement."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from phase3113_replay import VerifiedRuns, bind, read, serve, workspace
from deploy.test_archive_client import save

OUT=ROOT/'tests/gpt5/result/b39_gate_input_coordinates_v1'
SOURCE=OUT.parent/'routine-work/run-xo7oqc02'


def verify(entry,close):
    dest=Path(close['path'])
    rows={r['case_id']:r for r in map(json.loads,(dest/'case_results.jsonl').read_bytes().splitlines())}
    questions={r['case_id']:r for r in map(json.loads,(SOURCE/'questions.jsonl').read_bytes().splitlines())}
    count=0
    with np.load(dest/'coordinate-fields.npz',allow_pickle=False) as data:
        normalized,weights,ids=(data[k] for k in ('normalized','weights','case_ids'))
    t0=time.monotonic()
    for number,case in enumerate(ids.tolist(),1):
        row=rows[case]
        q=questions[case]
        manifest=workspace.manifest(entry['id'],'private',case_id=case)
        view=manifest['study']['inputCoordinates']
        assert view['run']==close['run'] and view['receipt']==close['receipt'] and view['raw']==row['raw']
        assert manifest['caseId']==case and manifest['text']==q['prompt'] and view['dot']==row['dot']
        p=row['pair'];n=normalized[row['field_row']]
        checks={'normalized':n,'gate_terms':n*weights[0],'value_terms':n*weights[1]}
        if p:
            b,y=(rows[p[k]] for k in ('blue','yellow'))
            delta=normalized[b['field_row']].astype(float)-normalized[y['field_row']]
            assert view['pair']['other']==(y if case==b['case_id'] else b)['case_id']
            assert view['pair']['selected']==p['selected'] and view['pair']['pred']==p['pred']
            checks.update(gate_delta=delta*weights[0],value_delta=delta*weights[1])
        for key,expected in checks.items():
            block=workspace.observation_block(entry['id'],'private',39,key,case_id=case)
            assert block['position']==q['token']['read'] and block['tokenId']==q['token']['ids'][block['position']]
            assert block['caseId']==case and block['dtypes']['input_read_coordinate']=='float32'
            v=np.frombuffer(base64.b64decode(block['fields']['input_read_coordinate']),'<f4')
            np.testing.assert_array_equal(v,expected.astype('<f4'))
            count+=len(v)
        if number%32==0:
            elapsed=time.monotonic()-t0
            print(f'回放 {number}/{len(rows)}，已用 {elapsed:.1f}s，预计剩余 {elapsed*(len(rows)-number)/number:.1f}s',flush=True)
    save(OUT/'3d-readback.json',dict(cases=len(rows),coordinate_values=count,run=close['run'],receipt=close['receipt']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    entry=next(r for r in read(workspace.SEED/'catalog.json')['archives'] if r['id']=='phase3134-input-coordinates')
    close=read(OUT/'closeout.json')
    assert entry['analysisRun']==close['run'] and entry['run']==close['source'] and close['state']=='completed'
    studies=[(key,entry['title'],path,entry['caseId'],entry['location']) for key,path in
             [(entry['id'],SOURCE),('analysis-fields',close['path'])]]
    records=VerifiedRuns(studies,phase=3134)
    records.entries={entry['id']:entry}
    bind(records)
    if args.serve:
        serve(records,args.serve)
    else:
        verify(entry,close)
