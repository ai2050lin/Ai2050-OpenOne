"""Read back native and computed 3D fields for every archived question."""
import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from phase3113_replay import VerifiedRuns, bind, read, save, serve, verify, workspace


def check(runs, entry, source, derived, close, out):
    verify(runs)
    identity=entry['id']
    cases=[json.loads(line) for line in (derived/'case_results.jsonl').read_bytes().splitlines()]
    summary=read(derived/'conclusion.json')
    with np.load(derived/'columns.npz',allow_pickle=False) as archive:
        units=archive['units'].tolist()
        columns=archive['columns'].astype(np.float64)
    if len(cases)!=128 or len({r['case_id'] for r in cases})!=128:
        raise ValueError('Incomplete or repeated questions')
    for r in cases:
        case=r['case_id']
        doc=workspace.manifest(identity,'private',case_id=case)
        fields=doc['study']['unitCancellation']
        assert fields['analysisRun']==close['run'] and fields['receipt']==close['receipt']
        assert doc['study']['units']==units and fields['leader']==r['leader'] and fields['terms']==r['terms']
        assert fields['cancel']==r['cancel'] and fields['drive']==r['drive']
        assert all(row['position']==r['position'] and row['tokenId']==r['token_id'] for row in doc['rows'])
        with np.load(source/r['source_file'],allow_pickle=False) as raw:
            i=r['source_row']
            assert raw['case_ids'][i]==case and raw['case_ids'][i^1]==r['donor']
            clean=workspace.observation_block(identity,'private',39,'clean',case_id=case)
            assert clean['mlpIndices']==units
            for j,key in enumerate(('mlp_gate','mlp_value','mlp_activation')):
                v=np.frombuffer(base64.b64decode(clean['fields'][key]),'<f4')
                np.testing.assert_array_equal(v,raw['gua'][i,j])
        for arm in ('G','U','I','GU'):
            packet=workspace.observation_block(identity,'private',39,'project_'+arm,case_id=case)
            assert packet['caseId']==case and packet['sha256']==summary['columns_sha']
            assert packet['analysisReceipt']==close['receipt'] and packet['derivation']=='continuous_projection'
            computed=np.frombuffer(base64.b64decode(packet['fields']['residual_intervention']),'<f4')
            ref=np.sum(columns*np.asarray(r['terms'][arm]),axis=1).astype('<f4')
            np.testing.assert_allclose(computed,ref,rtol=1e-6,atol=1e-7)
    save(out/'3d-readback.json',dict(cases=len(cases),derived_vectors=len(cases)*4,native_mlp_scalars=len(cases)*len(units)*3,
                                    units=units,receipt=close['receipt'],source_receipt=summary['source_receipt']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    port=parser.parse_args().serve
    out=ROOT/'tests/gpt5/result/b39_unit_cancellation_v1'
    close=read(out/'closeout.json')
    derived=Path(close['path'])
    source=out.parent/'routine-work/run-rg0z25pl'
    entry=next(a for a in read(workspace.SEED/'catalog.json')['archives'] if a['id']=='phase3128-b39-unit-cancel')
    assert entry['run']==close['source'] and entry['analysisRun']==close['run']
    runs=VerifiedRuns([(name,entry['title'],str(path),entry['caseId'],entry['location'])
                       for name,path in [(entry['id'],source),('unit-proof',derived)]],phase=3128)
    runs.entries={entry['id']:entry}
    bind(runs)
    if port:
        serve(runs,port)
    else:
        check(runs,entry,source,derived,close,out)
