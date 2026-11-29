"""Check the same-case 3D packet against the original per-family arrays and verified receipt."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from phase3113_replay import VerifiedRuns,bind,read,save,serve,verify,workspace
from deploy.test_archive_client import Client
from shared.dist_protocol.test_archive import digest
from urllib.parse import urlencode
from urllib.request import Request


def official_closeout(entry,out,token):
    runs=out.parent/'routine'
    matches=[]
    for review in runs.glob('*/review.json'):
        doc=read(review)
        if doc.get('server_run_id')==entry['run']:
            matches.append(doc)
    if len(matches)!=1:
        raise ValueError('Expected one local registered run')
    work=Path(matches[0]['scratch']).resolve(strict=True)
    if not work.is_relative_to((out.parent/'routine-work').resolve(strict=True)):
        raise ValueError('Unexpected local archive location')
    local=read(work/'server-receipt.json')
    plan=read(work/'protocol.json')
    client=Client(token_file=token)
    receipt=client.request('/runs/'+entry['run']+'/receipt?verify=true')
    if (not receipt['readback_verified'] or receipt['archive_state']!='server_verified'
            or receipt['receipt_sha256']!=local['receipt_sha256'] or receipt['plan_sha256']!=digest(plan)):
        raise ValueError('Local and server proofs differ')
    params=urlencode(dict(target='B39/U16269',method=plan['analysis']['method_version']))
    query=client.request('/runs?'+params)
    if not any(i['id']==entry['run'] for i in query['items']):
        raise ValueError('Official method and native unit search missed the study')
    a=next(a for a in receipt['artifacts'] if a['role']=='case_results' and a['name']=='case_results.jsonl')
    req=Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth)
    with client.http.open(req,timeout=60) as response:
        data=response.read(a['size']+1)
    if len(data)!=a['size'] or hashlib.sha256(data).hexdigest()!=a['sha256'] or data!=(work/a['name']).read_bytes():
        raise ValueError('Official downloaded case data differs')
    save(out/'closeout.json',dict(run=entry['run'],receipt=receipt['receipt_sha256'],path=str(work),
        state=read(work/'conclusion.json')['state'],evidence=receipt['evidence_status'],artifacts=len(receipt['artifacts']),
        target_query=query['applied_filters'],cases=len(data.splitlines()),case_sha=a['sha256']))


def check(runs,entry,path,out):
    verify(runs)
    identity=entry['id']
    cases=[json.loads(l) for l in (path/'case_results.jsonl').read_bytes().splitlines()]
    questions={r['case_id']:r for r in (json.loads(l) for l in (path/'questions.jsonl').read_bytes().splitlines())}
    receipt=read(path/'server-receipt.json')
    assert len(cases)==len(questions)==128
    arms=0
    for r in cases:
        case=r['case_id']
        doc=workspace.manifest(identity,'private',case_id=case)
        q=questions[case]; i=r['native_row']
        assert doc['receiptSha256']==receipt['receipt_sha256'] and doc['text']==q['prompt']
        assert all(v['position']==q['token']['read'] and v['tokenId']==q['token']['ids'][-1] for v in doc['rows'])
        with np.load(path/r['native_file'],allow_pickle=False) as raw:
            assert raw['case_ids'][i]==case
            for k,j in [('clean',i),('donor',i^1)]:
                block=workspace.observation_block(identity,'private',39,k,case_id=case)
                assert block['mlpIndices']==[8578,720,6346,16269]
                for ix,m in enumerate(('mlp_gate','mlp_value','mlp_activation')):
                    v=np.frombuffer(base64.b64decode(block['fields'][m]),'<f4')
                    np.testing.assert_array_equal(v,raw['gua'][j,ix])
        if r['missing']:
            assert len(doc['rows'])==2 and doc['study']['missing']==r['missing']
            continue
        assert doc['study']['effects']==r['effects']
        with np.load(path/r['native_file'].replace('clean-','write-',1),allow_pickle=False) as raw:
            assert raw['case_ids'][i]==case
            for v in doc['rows'][2:]:
                name=v['key']
                block=workspace.observation_block(identity,'private',39,name,case_id=case)
                np.testing.assert_array_equal(np.frombuffer(base64.b64decode(block['fields']['residual_intervention']),'<f4'),raw[name][i])
                arms+=1
        assert len(doc['rows'])==20
    save(out/'3d-readback.json',dict(cases=len(cases),native_mlp_values=24*len(cases),write_control_fields=arms,
                                    source=receipt['run_id'],receipt=receipt['receipt_sha256']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    parser.add_argument('--verify-center',type=Path,metavar='TOKEN_FILE')
    args=parser.parse_args()
    port=args.serve
    out=ROOT/'tests/gpt5/result/b39_single_transfer_v1'
    entry=next(e for e in read(workspace.SEED/'catalog.json')['archives'] if e['id']=='phase3129-b39-single-transfer')
    if args.verify_center:
        official_closeout(entry,out,args.verify_center)
    close=read(out/'closeout.json')
    path=Path(close['path'])
    assert entry['run']==close['run'] and read(path/'server-receipt.json')['receipt_sha256']==close['receipt']
    runs=VerifiedRuns([(entry['id'],entry['title'],str(path),entry['caseId'],entry['location'])],phase=3129)
    runs.entries={entry['id']:entry}
    bind(runs)
    serve(runs,port) if port else check(runs,entry,path,out)
