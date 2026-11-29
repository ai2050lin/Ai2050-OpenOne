"""Read back the registered green-anchor run and verify its native 3D packets."""
import argparse
import base64
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import b39_green_anchor as study
from b39_single_transfer_replay import official_closeout
from phase3113_replay import VerifiedRuns,bind,serve,workspace
from deploy.test_archive_client import Client,save

def center_coverage(entry,token):
    client=Client(token_file=token)
    filters=dict(decision='new_acquisition',method='b39-green-anchor-transfer.v1',target='B39/U16269')
    result=client.request('/runs?'+urlencode(filters))
    if not any(r['id']==entry['run'] for r in result['items']):
        raise ValueError('Official combined type, method and exact unit query missed the verified run')
    url='/api/research/workspace/private/archives/'+entry['id']
    case=None
    try:
        import json
        with client.http.open(Request(client.base+url,headers=client.auth),timeout=30) as f:
            status=f.status;case=json.load(f).get('caseId')
    except HTTPError as exc:
        status=exc.code
    save(study.OUT/'center-coverage.json',dict(filters=filters,hits=result['total'],matched_run=entry['run'],
        formal_path=url,formal_status=status,formal_case=case))

def summarize_readouts(records):
    """Descriptive views of the frozen outcomes; use all eligible rows in each cell."""
    panels={}
    for frame in study.FRAMES:
        for pair in ('蓝绿','绿蓝','黄绿','绿黄'):
            subset=[r for r in records if r['frame']==frame and r['target']+r['rival']==pair]
            assert len(subset)==len({r['family_id'] for r in subset})==32
            cell=dict(free_correct=sum(r['free_correct'] for r in subset),boundary=sum(r['boundary'] for r in subset),
                      minimum_correct_probability=float(min(np.exp(r['clean']['groups'][r['target']]['logp']) for r in subset)),arms={})
            for arm in ('G','U','GU'):
                observed=[(r,r['effects'][arm]) for r in subset if arm in r['effects']]
                good=[(r,e) for r,e in observed if e['matched']]
                vals={}
                for color in study.COLORS:
                    vals[color]={}
                    for scale in ('raw','logp'):
                        diffs=[e['native']['groups'][color][scale]-e['control']['groups'][color][scale] for _,e in good]
                        vals[color][scale]=dict(median=float(np.median(diffs)),mean=float(np.mean(diffs))) if diffs else None
                cell['arms'][arm]=dict(tested=len(observed),matched=len(good),matched_readouts=vals,
                    unmatched=[r['case_id'] for r,e in observed if not e['matched']],
                    below_minimum=sum(e['dose']<.01 for _,e in observed),
                    outside_ratio_at_valid_dose=sum(e['dose']>=.01 and not e['matched'] for _,e in observed),
                    restored=sum(e['restored'] for _,e in observed),flips=sum(e['native']['top']!=r['clean']['top'] for r,e in observed),
                    dose_median=float(np.median([e['dose'] for _,e in good])) if good else None)
            panels[frame+' '+pair]=cell
    return panels

def verify(entry,close):
    origin=Path(close['path'])
    scored=study.roles.lines(origin/'case_results.jsonl')
    qs={q['case_id']:q for q in study.roles.lines(origin/'questions.jsonl')}
    assert len(scored)==len(qs)==256 and {r['case_id'] for r in scored}==qs.keys()
    identifier=entry['id']
    compare=0; vectors=0; lexical=0
    for i,row in enumerate(scored):
        case=row['case_id']; q=qs[case]; j=row['native_row']
        manifest=workspace.manifest(identifier,'private',case_id=case)
        view=manifest['study']
        assert manifest['receiptSha256']==close['receipt'] and manifest['text']==q['prompt']
        assert view['greenAnchor'] and view['unitValues']==row['unit'] and view['predictions']==row['predictions']
        assert view['evidenceStatus']==close['evidence'] and view['receiver']['index']==16269
        with np.load(origin/row['native_file'],allow_pickle=False) as raw:
            gua=raw['gua']; tokens=raw['case_ids'].tolist()
            assert view['pairId']==tokens[j^1] and tokens[j]==case
            assert study.vocabulary(raw['logits'][j],q['all_choices'])==view['clean'];lexical+=1
            for state,offset in [('clean',j),('donor',j^1)]:
                packet=workspace.observation_block(identifier,'private',39,state,case_id=case)
                assert packet['caseId']==case and packet['position']==q['token']['read'] and packet['tokenId']==q['token']['ids'][-1]
                assert packet['mlpIndices']==study.prior.UNITS
                for k,field in enumerate(('mlp_gate','mlp_value','mlp_activation')):
                    values=np.frombuffer(base64.b64decode(packet['fields'][field]),'<f4')
                    np.testing.assert_array_equal(values,gua[offset,k]);compare+=len(values)
        if row['missing']:
            assert len(manifest['rows'])==2 and view['missing']==row['missing']
            continue
        assert len(manifest['rows'])==8 and view['effects']==row['effects'] and row['donor']==tokens[j^1]
        with np.load(origin/row['write_file'],allow_pickle=False) as raw:
            for arm in ('G','U','GU'):
                e=view['effects'][arm]
                assert e['restored'] and e['matched']==(e['dose']>=.01 and .9*e['dose']<=e['control_dose']<=1.1*e['dose'])
                for key,kind in [(arm,'native'),('control_'+arm,'control')]:
                    packet=workspace.observation_block(identifier,'private',39,key,case_id=case)
                    assert packet['position']==row['position'] and packet['tokenId']==row['token_id']
                    v=np.frombuffer(base64.b64decode(packet['fields']['residual_intervention']),'<f4')
                    np.testing.assert_array_equal(v,raw[key][j]);vectors+=1
                    for pair in e[kind]['groups'].values():
                        np.testing.assert_allclose(pair['raw'],np.logaddexp.reduce(pair['tokens']),rtol=0,atol=1e-12)
                        assert pair['logp']==pair['raw']-e[kind]['logZ']
                    lexical+=1
        if (i+1)%32==0:print(f'replay {i+1}/256',flush=True)
    save(study.OUT/'3d-readback.json',dict(cases=len(scored),native_mlp_values=compare,write_control_fields=vectors,
                                          vocabulary_states=lexical,receipt=close['receipt']))
    save(study.OUT/'readout-audit.json',dict(receipt=close['receipt'],families=len({r['family_id'] for r in scored}),
         cells=summarize_readouts(scored)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--serve',type=int)
    p.add_argument('--verify-center',type=Path)
    a=p.parse_args()
    entry=next(e for e in study.roles.read(workspace.SEED/'catalog.json')['archives'] if e['id']=='phase3132-green-anchor')
    if a.verify_center:
        official_closeout(entry,study.OUT,a.verify_center)
        center_coverage(entry,a.verify_center)
    close=study.roles.read(study.OUT/'closeout.json')
    assert entry['run']==close['run']
    run=VerifiedRuns([(entry['id'],entry['title'],close['path'],entry['caseId'],entry['location'])],phase=3132)
    run.entries={entry['id']:entry};bind(run)
    if a.serve:serve(run,a.serve)
    else:verify(entry,close)
