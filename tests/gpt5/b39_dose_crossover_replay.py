"""Verify every geometry field and every no-data condition against both receipts."""
import argparse
import base64
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT/'tests/gpt5')]
from phase3113_replay import VerifiedRuns, bind, read, save, serve, verify, workspace
from shared.dist_protocol.test_archive import file_sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    out=ROOT/'tests/gpt5/result/b39_dose_crossover_calibration_v1'
    source=out.parent/'routine-work/run-rg0z25pl'
    close=read(out/'closeout.json')
    derived=Path(close['path'])
    identity='phase3126-b39-common-dose'
    entry=next(e for e in read(workspace.SEED/'catalog.json')['archives'] if e['id']==identity)
    if close['run']!=entry['analysisRun'] or close['source']!=entry['run']:
        raise ValueError('Catalog and receipt differ')
    sources=[(k,entry['title'],str(path),entry['caseId'],entry['location'])
             for k,path in [(identity,source),('calibration-proof',derived)]]
    runs=VerifiedRuns(sources,phase=3126)
    runs.entries={identity:entry}
    bind(runs)
    if args.serve:
        serve(runs,args.serve)
        return
    verify(runs)
    seal=read(derived/'geometry-seal.json')
    checked=missing=0
    for case,row in seal['rows'].items():
        doc=workspace.manifest(identity,'private',case_id=case)
        cal=doc['study']['calibration']
        assert cal['receipt']==close['receipt'] and cal['missing']==row['missing']
        assert all(r['position']==row['position'] and r['tokenId']==row['token_id'] for r in doc['rows'])
        if row['missing']:
            assert not any(r['key'].startswith('matched_') for r in doc['rows'])
            missing+=1
            continue
        path=derived/row['vector_file']
        with np.load(path,allow_pickle=False) as raw:
            i=row['source_row']
            for field,name,j in [('matched_own','edit',i),('matched_other','edit',i^2),('matched_control','control',i)]:
                packet=workspace.observation_block(identity,'private',39,field,case_id=case)
                assert packet['sha256']==file_sha(path) and packet['caseId']==case
                data=np.frombuffer(base64.b64decode(packet['fields']['residual_intervention']),'<f4')
                np.testing.assert_array_equal(data,raw[f'{name}_{j}'])
                assert raw['case_ids'][j]==(row['partner'] if j!=i else case)
        checked+=1
    save(out/'3d-readback.json',dict(receipt=close['receipt'],cases=len(seal['rows']),with_vectors=checked,
                                   missing_geometry=missing,default=entry['caseId']))


if __name__=='__main__':
    main()
