"""Verify archived vocabulary readouts in the native same-question playback."""
import argparse
import base64
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from phase3113_replay import VerifiedRuns,bind,read,save,serve,verify,workspace
from deploy.test_archive_client import Client
from shared.dist_protocol.test_archive import file_sha


def check(runs,entry,source,derived,close,out):
    verify(runs)
    identity=entry['id']
    rows=[json.loads(l) for l in (derived/'case_results.jsonl').read_bytes().splitlines()]
    qs={r['case_id']:r for r in map(json.loads,(source/'questions.jsonl').read_bytes().splitlines())}
    assert len(rows)==len(qs)==128
    count=0
    for r in rows:
        case=r['case_id']; i=r['source_row']
        q=qs[case]; doc=workspace.manifest(identity,'private',case_id=case)
        display=doc['study']['colorReadout']
        assert display['receipt']==close['receipt'] and display['evidenceStatus']==close['evidence']
        packet=read(derived/r['file'])
        detail=packet['rows'][i]; donor=packet['rows'][i^1]
        assert display['arms']==detail['arms'] and display['choices']==q['choices'] and doc['text']==q['prompt']
        assert detail['case_id']==case and display['baseline']==detail['baseline'] and display['donorBaseline']==donor['baseline']
        assert all(row['position']==q['token']['read'] and row['tokenId']==q['token']['ids'][-1] for row in doc['rows'])
        tail=r['file'].replace('readout-','').replace('.json','.npz')
        with np.load(source/('clean-'+tail),allow_pickle=False) as clean:
            z=clean['logits'][i].astype('float64')
            assert clean['case_ids'][i]==case and clean['case_ids'][i^1]==donor['case_id']
            logz=np.logaddexp.reduce(z)
            for u in q['choices']['蓝']+q['choices']['黄']:
                t=display['baseline']['tokens'][str(u)]
                assert t['raw']==z[u] and t['rank']==1+np.sum(z>z[u]) and abs(t['logp']-(z[u]-logz))<1e-8
            raw=workspace.observation_block(identity,'private',39,'clean',case_id=case)
            for j,k in enumerate(('mlp_gate','mlp_value','mlp_activation')):
                np.testing.assert_array_equal(np.frombuffer(base64.b64decode(raw['fields'][k]),'<f4'),clean['gua'][i,j])
        with np.load(source/('write-'+tail),allow_pickle=False) as writes:
            for prefix in ('','control_'):
                key=prefix+r['large_arm']
                field=workspace.observation_block(identity,'private',39,key,case_id=case)
                np.testing.assert_array_equal(np.frombuffer(base64.b64decode(field['fields']['residual_intervention']),'<f4'),writes[key][i])
        count+=1+2*len(display['arms'])
    save(out/'3d-readback.json',dict(cases=len(rows),vocabulary_states=count,color_token_observations=count*4,
                                    native_control_vectors=2*len(rows),receipt=close['receipt']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    parser.add_argument('--verify-center',type=Path)
    args=parser.parse_args()
    out=ROOT/'tests/gpt5/result/b39_color_readout_v1'
    close=read(out/'closeout.json')
    derived=Path(close['path']);source=out.parent/'routine-work/run-xhfl1xp6'
    entry=next(e for e in read(workspace.SEED/'catalog.json')['archives'] if e['id']=='phase3130-b39-color-readout')
    assert (entry['analysisRun'],entry['run'])==(close['run'],close['source'])
    if args.verify_center:
        client=Client(token_file=args.verify_center)
        params=dict(method='b39-color-vocabulary-readout.v1',target='B39/U16269')
        query=client.request('/runs?'+urlencode(params))
        assert any(row['id']==close['run'] for row in query['items']) and query['applied_filters']==params
        proof=client.request('/runs/'+close['run']+'/receipt?verify=true')
        assert proof['readback_verified'] and proof['receipt_sha256']==close['receipt']
        a=next(a for a in proof['artifacts'] if a['role']=='case_results')
        req=Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth)
        with client.http.open(req,timeout=60) as response:
            data=response.read(a['size']+1)
        assert file_sha(derived/a['name'])==a['sha256'] and data==(derived/a['name']).read_bytes()
        save(out/'center-readback.json',dict(query=params,hits=query['total'],receipt=proof['receipt_sha256'],
             rows=len(data.splitlines()),sha=a['sha256'],size=len(data)))
    sources=[(key,entry['title'],str(path),entry['caseId'],entry['location'])
             for key,path in [(entry['id'],source),('vocab-proof',derived)]]
    runs=VerifiedRuns(sources,phase=3130);runs.entries={entry['id']:entry};bind(runs)
    serve(runs,args.serve) if args.serve else check(runs,entry,source,derived,close,out)
