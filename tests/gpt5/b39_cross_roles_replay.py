"""Verify same-token provenance and numeric agreement for the four-color role view."""
import argparse
import base64
from pathlib import Path
import sys

import numpy as np
import b39_cross_roles as research

sys.path.insert(0,str(research.ROOT/'tests/glm5'))
from phase3113_replay import VerifiedRuns,bind,serve,workspace

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    close=research.read(research.OUT/'closeout.json')
    entry=next(e for e in research.read(workspace.SEED/'catalog.json')['archives'] if e['id']=='phase3131-cross-color-roles')
    assert entry['analysisRun']==close['run'] and entry['run']==research.PARENT
    setup=[(key,entry['title'],str(path),entry['caseId'],entry['location']) for key,path in
           [(entry['id'],research.SOURCE),('derived',Path(close['path']))]]
    runs=VerifiedRuns(setup,phase=3131)
    runs.entries={entry['id']:entry}
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
        return
    records=research.lines(Path(close['path'])/'case_results.jsonl')
    pairs=0
    seen=set()
    for row in records:
        case=row['case_id']
        packet=workspace.manifest(entry['id'],'private',case_id=case)
        role=packet['study']['roleComparison']
        field=workspace.observation_block(entry['id'],'private',39,'clean',case_id=case)
        assert role['receipt']==close['receipt'] and role['evidenceStatus']==close['evidence']
        assert field['caseId']==case and field['tokenId']==row['token_id'] and field['position']==row['position']
        assert field['mlpIndices']==research.UNITS
        for measure,key in [('mlp_gate','G'),('mlp_value','U'),('mlp_activation','A')]:
            arr=np.frombuffer(base64.b64decode(field['fields'][measure]),dtype='<f4')
            assert np.array_equal(arr,[row['units'][str(u)][key] for u in research.UNITS])
        assert role['values']==row['units']['16269'] and role['pairs']==row['contrasts']
        seen.add(case); pairs+=len(role['pairs'])
    expected=sum(p['n'] for p in research.read(Path(close['path'])/'conclusion.json')['panels'].values())
    assert len(seen)==768 and pairs==2*expected and expected==64*len(research.CONTRASTS)
    research.save(research.OUT/'3d-readback.json',dict(cases=len(seen),linked_pairs=pairs//2,
        scalar_checks=len(seen)*3*4,receipt=close['receipt'],local=True))
    print('3D',len(seen),pairs//2)

if __name__=='__main__':
    main()
