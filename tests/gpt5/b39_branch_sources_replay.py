"""Verify the archived B39 branch interventions and replay individual native fields."""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/glm5'), str(ROOT)]
from phase3113_replay import VerifiedRuns, bind, read, serve, workspace
from deploy.test_archive_client import Client, save
from deploy.workspace_study_replay import branch_source_fields
from b39_single_transfer_replay import official_closeout
from shared.dist_protocol.test_archive import digest,file_sha

OUT = ROOT / 'tests/gpt5/result/b39_input_attention_sources_v1'
ENTRY = 'phase3135-branch-sources'


def verify_weight_rows(work, source_sha):
    from types import SimpleNamespace
    import torch
    from b39_gate_input_coordinates import projections
    from long_color_binding import progress
    from shared.dist_protocol.mechanism_trace import GpuLease
    cases={r['case_id']:r for r in map(json.loads,(work/'case_results.jsonl').read_bytes().splitlines())}
    source_names=sorted({r['source_file'] for r in cases.values() if r.get('source_file')})
    count=0
    max_dot_error=np.zeros(2)
    with GpuLease(), torch.no_grad():
        start=time.monotonic()
        progress('原权重复算 B39 两行',0,len(source_names),start,SimpleNamespace(t=torch))
        norm,gate,up=projections()
        dense=gate.new_zeros((4,736,5120))
        weights=torch.stack([gate[16269],up[16269]]).float().cpu().numpy().astype(float)
        for n,name in enumerate(source_names,1):
            with np.load(work/name,allow_pickle=False) as pack:
                rows=[cases[k] for k in pack['case_ids'].tolist()]
                pos=(torch.arange(4,device='cuda'),torch.tensor([r['position'] for r in rows],device='cuda'))
                dense[pos]=torch.as_tensor(pack['post'],device='cuda').bfloat16()
                normalized=norm(dense)
                readouts=np.stack([torch.nn.functional.linear(normalized,w)[pos][:,16269].float().cpu().numpy()
                                   for w in (gate,up)],axis=1)
                np.testing.assert_array_equal(readouts,pack['gua'][:,:2])
                terms=normalized[pos].float().cpu().numpy().astype(float) @ weights.T
                max_dot_error=np.maximum(max_dot_error,np.abs(terms-readouts).max(axis=0))
                count+=len(rows)
            if n%8==0 or n==len(source_names):
                progress('原权重复算 B39 两行',n,len(source_names),start,SimpleNamespace(t=torch))
    save(work/'branch-weight-readback.json',dict(case_results_sha256=source_sha,native_exact_cases=count,
         unit=16269,block=39,kernel_shape=[4,736,5120],max_float64_dot_error=max_dot_error.tolist(),
         verification_script_sha256=file_sha(Path(__file__))))


def publish_lookup(entry, token):
    """Attach a family-pair lookup to the existing run, keeping every original artifact intact."""
    client=Client(token_file=token)
    run=client.request('/runs/'+entry['run'])
    version=client.request('/runs/'+entry['run']+'/receipt?verify=true')
    if run['state']!='completed' or version['archive_state']!='server_verified' or not version['readback_verified']:
        raise ValueError('The original execution is not ready for indexing')
    review=next(r for p in (OUT.parent/'routine').glob('*/review.json') if (r:=read(p)).get('server_run_id')==entry['run'])
    work=Path(review['scratch']).resolve(strict=True)
    if not work.is_relative_to((OUT.parent/'routine-work').resolve(strict=True)):
        raise ValueError('Invalid work directory')
    rec=read(work/'conclusion.json')
    cases=work/'case_results.jsonl'
    original=next(a for a in version['artifacts'] if a['name']==cases.name)
    if original['sha256']!=file_sha(cases) or rec['run_id']!=entry['run']:
        raise ValueError('Case or run mismatch in source evidence')
    weight_check=work/'branch-weight-readback.json'
    if not weight_check.exists():
        verify_weight_rows(work,original['sha256'])
    evidence=read(weight_check)
    if evidence['case_results_sha256']!=original['sha256'] or evidence['native_exact_cases']!=sum(1 for row in
            map(json.loads,cases.read_bytes().splitlines()) if row.get('source_file')):
        raise ValueError('Weight verification source differs')
    method=run['plan']['analysis']['method_version']
    panels={}
    natural={}
    for row in map(json.loads,cases.read_bytes().splitlines()):
        if row.get('source_file'):
            group=natural.setdefault(row['frame'],dict(cases=0,exact=0,intervened=0,failed=[]))
            group['cases']+=1
            group['exact']+=int(row['free_correct'])
            group['intervened']+=int(bool(row['effects']))
            if not row['free_correct']:
                group['failed'].append(dict(case=row['case_id'],expected=row['target'],actual=row['free_text'],
                                            eos=row['free_ended'],reason=row['missing']))
        pair=row.get('pair')
        if not pair or row['case_id']!=pair['blue']:
            continue
        panel=row['frame']+' '+pair['kind']
        bins=panels.setdefault(panel,dict(qualifying=[],opposite_or_below_threshold=[],ineligible=[]))
        kind='ineligible' if not pair['eligible'] else (
            'qualifying' if pair['share']>=.60 and pair['gap']>.10 else 'opposite_or_below_threshold')
        bins[kind].append(dict(family=row['family_id'],blue=pair['blue'],yellow=pair['yellow'],
            expected_source=pair['predicted'],share=pair['share'],corrected_advantage=pair['gap'],matched=pair['matched']))
    for name,bins in panels.items():
        failures={p['blue'] for kind,ls in bins.items() if kind!='qualifying' for p in ls}
        if failures!=set(rec['cells'][name]['counters']):
            raise ValueError('Index and registered family outcomes disagree')
    lookup=work/'branch-source-case-index.json'
    save(lookup,dict(schema='branch_source_case_index.v1',run=entry['run'],model_snapshot=entry['snapshot'],
         method=method,target='B39/U16269',case_results_sha256=original['sha256'],panels=panels,
         behavior=natural,scientific_state=rec['state']))
    final=run['final']
    previous=next((a for a in final['artifacts'] if a['name']==lookup.name),None)
    if previous:
        if previous['sha256']!=file_sha(lookup):
            raise ValueError('Index content conflicts with an existing revision')
    else:
        count=sum(len(x['opposite_or_below_threshold']) for name,x in panels.items() if not name.startswith('practice '))
        excluded=sum(len(x['ineligible']) for name,x in panels.items() if not name.startswith('practice '))
        if rec['state'].startswith('behavior_gate_failed'):
            note='；'.join(f'{frame} 自由作答 {g["exact"]}/{g["cases"]}、进入干预 {g["intervened"]} 题'
                         for frame,g in natural.items())+'。留出行为停门。逐题原文、答错样本和发现配对见 branch-source-case-index.json。'
        else:
            note=f'独立家族按问法及颜色角色分别计数，{count} 个合格配对未同时达到预注册的两项个体效果标准，另有 {excluded} 个配对不满足测量门。按两道原题 ID 见 branch-source-case-index.json。'
        additional=[dict(name=path.name,role='derived',retention='core',availability='uploaded',**client.upload(path))
                    for path in (lookup,weight_check)]
        update={**final,'counterexamples':note,'artifacts':[*final['artifacts'],*additional]}
        save(OUT/'pre-index-receipt.json',version)
        client.request('/runs/'+entry['run']+'/revisions',dict(parent_manifest_sha256=version['manifest_sha256'],final=update))
        version=client.request('/runs/'+entry['run']+'/receipt?verify=true')
        if version['manifest_sha256']!=digest(update):
            raise ValueError('Unexpected revision hash')
    if not version['readback_verified'] or version['archive_state']!='server_verified':
        raise ValueError('Revised receipt failed verification')
    a=next(a for a in version['artifacts'] if a['name']==lookup.name)
    request=Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth)
    with client.http.open(request,timeout=60) as response:
        if response.read(a['size']+1)!=lookup.read_bytes():
            raise ValueError('Published family index differs')
    save(work/'server-receipt.json',version)
    save(OUT/'index-revision.json',dict(run=entry['run'],receipt=version['receipt_sha256'],sha=a['sha256'],
         panels={name:{k:len(v) for k,v in b.items()} for name,b in panels.items()},
         revisions=client.request('/runs/'+entry['run']+'/revisions')['items']))


def official(entry, token):
    official_closeout(entry, OUT, token)
    close = read(OUT / 'closeout.json')
    w = Path(close['path'])
    receipt = read(w / 'server-receipt.json')
    client = Client(token_file=token)
    names = ['source-000.npz', 'branch-000.npz', 'source-071.npz', 'branch-071.npz']
    checked = {'case_results.jsonl': close['case_sha']}
    for artifact in receipt['artifacts']:
        if artifact['name'] not in names:
            continue
        request = Request(client.base+'/api/test-archive/objects/'+artifact['sha256'], headers=client.auth)
        with client.http.open(request, timeout=60) as response:
            data = response.read(artifact['size']+1)
        if len(data)!=artifact['size'] or hashlib.sha256(data).hexdigest()!=artifact['sha256']:
            raise ValueError('Downloaded source or branch failed verification')
        checked[artifact['name']] = artifact['sha256']
    filters = dict(method=close['target_query']['method'], target='B39/U16269', decision='new_acquisition')
    result = client.request('/runs?'+urlencode(filters))
    if not any(r['id']==entry['run'] for r in result['items']):
        raise ValueError('Exact method, decision and unit search failed')
    params=urlencode(dict(source='run',counter='true',q=entry['run'],target='B39/U16269',limit=4))
    search=Request(client.base+'/api/research/workspace/private/evidence?'+params,headers=client.auth)
    with client.http.open(search,timeout=120) as response:
        evidence=json.load(response)
    found=any(r.get('run_id')==entry['run'] and r.get('counter') for r in evidence['items'])
    official_run=next(r for r in result['items'] if r['id']==entry['run'])
    save(OUT/'record-metadata.json',dict(run=entry['run'],receipt=close['receipt'],
        fields={k:official_run[k] for k in ('reason','decision','source_run_id','preflight_id','final')}))
    request = Request(client.base+'/api/research/workspace/private/archives/'+ENTRY, headers=client.auth)
    try:
        with client.http.open(request,timeout=60) as response:
            status = response.status
            if json.load(response)['run'] != entry['run']:
                raise ValueError('Published workspace entry identifies a different run')
    except HTTPError as exc:
        if exc.code != 404:
            raise
        status = 404
    save(OUT/'center-readback.json',dict(run=entry['run'],receipt=close['receipt'],filters=filters,
         hits=result['total'],objects=checked,counter_filter_hit=bool(found),formal_replay_http=status))


def rounded_bf16(f):
    bits = np.ascontiguousarray(f,dtype='<f4').view('<u4')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view('<f4')


def verify(entry, close):
    w = Path(close['path'])
    scored = {r['case_id']:r for r in map(json.loads,(w/'case_results.jsonl').read_bytes().splitlines())}
    questions = {q['case_id']:q for q in map(json.loads,(w/'questions.jsonl').read_bytes().splitlines())}
    assert scored.keys()==questions.keys() and len(scored)==288
    stats=Counter()
    flips=Counter()
    eligible={}
    started=time.monotonic()
    for count,(case,r) in enumerate(scored.items(),1):
        q=questions[case]
        if not r.get('source_file'):
            assert r['missing']
            stats['missing']+=1
            continue
        doc=workspace.manifest(ENTRY,'private',case_id=case)
        s=doc['study']
        assert doc['caseId']==case and doc['text']==q['prompt'] and doc['run']==close['run']
        assert doc['receiptSha256']==close['receipt'] and s['expected']==q['expected'] and s['actual']==r['free_text']
        assert s['receiver']==dict(layer=40,module='mlp',index=16269)
        def read_block(key):
            block=workspace.observation_block(ENTRY,'private',39,key,case_id=case)
            assert block['caseId']==case and block['run']==doc['run']
            assert (block['position'],block['tokenId'])==(q['token']['read'],q['token']['ids'][-1])
            return block
        def compare(key,expected):
            b=read_block(key)
            assert b['dtypes']['branch_residual']=='float32'
            actual=np.frombuffer(base64.b64decode(b['fields']['branch_residual']),'<f4')
            np.testing.assert_array_equal(actual,expected)
            assert s['peaks'][key]==int(np.argmax(np.abs(expected)))
            stats['residual_coordinates']+=len(actual)
        clean=read_block('clean')
        assert clean['mlpIndices']==[16269]
        i=r['native_row']
        with np.load(w/r['source_file'],allow_pickle=False) as raw:
            assert raw['case_ids'][i]==case
            post=raw['post'][i]
            x=raw['x']; a=raw['a']
            np.testing.assert_array_equal(rounded_bf16(x[i]+a[i]),post)
            for key in ['x','a','post','final']:
                compare(key,raw[key][i])
            for j,k in enumerate(['mlp_gate','mlp_value','mlp_activation']):
                value=np.frombuffer(base64.b64decode(clean['fields'][k]),'<f4').item()
                assert value==raw['gua'][i,j]==r['gua'][j]
                stats['unit_values']+=1
        if r.get('write_file'):
            p=r['pair']
            donor=scored[r['donor']]
            assert q['family_id']==donor['family_id'] and s['donor']==donor['case_id']
            with np.load(w/r['write_file'],allow_pickle=False) as raw:
                assert raw['case_ids'][i]==case and raw['case_ids'][i^2]==r['donor']
                for key,swapped in [('x',x[i^2]+a[i]),('a',x[i]+a[i^2])]:
                    effect=r['effects'][key]; edit=raw[key][i]; ctrl=raw['control_'+key][i]
                    np.testing.assert_array_equal(rounded_bf16(swapped)-post,edit)
                    signed=np.roll(edit,137).copy()
                    signed[1::2]*=-1
                    np.testing.assert_array_equal(rounded_bf16(post+signed)-post,ctrl)
                    compare('edit_'+key,edit); compare('edit_control_'+key,ctrl)
                    expected=effect['dose']>=.01 and .9*effect['dose']<=effect['control_dose']<=1.1*effect['dose']
                    assert expected==effect['matched'] and effect['restored']
                    stats['swaps']+=1;stats['dose_matched']+=int(expected)
                    flips[r['split']+'_'+key+'_edit']+=int(effect['output']['top']!=r['clean']['top'])
                    flips[r['split']+'_'+key+'_control']+=int(effect['control_output']['top']!=r['clean']['top'])
            if case==p['blue']:
                metrics=p['terms']['G' if p['kind']=='target' else 'U']
                np.testing.assert_allclose(sum(metrics['phi'].values()),metrics['delta'],atol=1e-9)
                bucket=eligible.setdefault(r['frame']+' '+p['kind'],[])
                bucket.append((r['family_id'],p))
        stats['cases']+=1
        stats['free_correct']+=int(r['free_correct'] and r['free_ended'])
        if count%32==0:
            elapsed=time.monotonic()-started
            print(f'回放 {count}/{len(scored)}，已用 {elapsed:.1f}s，预计剩余 {elapsed*(len(scored)/count-1):.1f}s',flush=True)
    summary=read(w/'conclusion.json')
    reference=next(row for row in scored.values() if row.get('write_file'))
    expected_errors=[]
    rec=workspace.archive().get(entry['run'])
    mdl=workspace.lookup_model(entry['snapshot'])
    for label,changes,exc in [('token',{'token_id':-1},ValueError),('donor',{'donor':reference['case_id']},ValueError),
                              ('missing',{'source_file':None,'missing':'原场未采'},FileNotFoundError)]:
        try:
            branch_source_fields(workspace.archive(),rec['plan'],rec['receipt'],mdl,
                questions[reference['case_id']],{**reference,**changes},summary,None)
        except exc:
            expected_errors.append(label)
        else:
            raise AssertionError('Invalid playback accepted: '+label)
    cells={}
    for panel,items in eligible.items():
        original=summary['cells'][panel]
        assert len(set(f for f,p in items))==len(items)==original['n']
        pairs=[p for f,p in items if p['eligible']]
        assert (len(pairs),sum(p['share']>=.6 for p in pairs),sum(p['gap']>.1 for p in pairs))==(
            original['eligible'],original['native_wins'],original['corrected_wins'])
        label='G' if panel.endswith('target') else 'U'
        terms=[p['terms'][label] for p in pairs]
        cells[panel]=dict(eligible=len(pairs),n=len(items),matched_win=original['corrected_wins'],
            native_win=original['native_wins'],passed=original['passed'],ci=original['ci'],
            median_phi={k:float(np.median([t['phi'][k] for t in terms])) for k in ['x','a']} if terms else {},
            median_interaction=float(np.median([t['interaction'] for t in terms])) if terms else None,
            example=original['counters'][:1])
    save(OUT/'3d-readback.json',dict(run=entry['run'],receipt=close['receipt'],counts=stats,cells=cells,
         baseline=summary['baselines'],behavior={k:v['passed'] for k,v in summary['behavior'].items()},
         rejected_invalid=expected_errors,top_changes=flips))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',type=int)
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    entry=next(r for r in read(workspace.SEED/'catalog.json')['archives'] if r['id']==ENTRY)
    if args.token_file:
        publish_lookup(entry,args.token_file)
        official(entry,args.token_file)
    close=read(OUT/'closeout.json')
    assert close['run']==entry['run']
    records=VerifiedRuns([(ENTRY,entry['title'],Path(close['path']),entry['caseId'],entry['location'])],phase=3135)
    metadata=read(OUT/'record-metadata.json')
    assert (metadata['run'],metadata['receipt'])==(entry['run'],close['receipt'])
    records.records[entry['run']].update(metadata['fields'])
    records.entries={ENTRY:entry}
    bind(records)
    if args.serve:
        serve(records,args.serve)
    else:
        verify(entry,close)
