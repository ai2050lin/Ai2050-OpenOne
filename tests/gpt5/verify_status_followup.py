"""Verify the two private archives, their case indexing, and one existing Goodfire work unit."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import b39_status_prospective as prep
import b39_status_margin_forecast as prior
from deploy import workspace_evidence as evidence
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import file_sha
from scripts.prepare_fleet_release_review import Center

QA = prior.ROOT/'tests/gpt5/result/workflow_followup_qa'


class LocalReceipts:
    def __init__(self):
        self.runs = []
        self.objects = {}
        for directory in (prior.OUT,prep.OUT):
            receipt = prior.read(directory/'server-receipt.json')
            assert receipt['archive_state']=='server_verified' and receipt['readback_verified']
            for a in receipt['artifacts']:
                path = directory/a['name']
                assert file_sha(path)==a['sha256']
                self.objects[a['sha256']] = path
            self.runs.append(prior.read(directory/'registration.json') | dict(state='completed',
                archive_state=receipt['archive_state'],receipt=receipt,final={'summary':'verified local evaluation'}))

    def search_inventory(self):
        return self.runs

    def download(self, sha):
        return self.objects[sha]


def local():
    store = LocalReceipts()
    omissions = Counter()
    with patch.object(evidence.workspace,'archive',return_value=store),patch.object(evidence,'observation_refs',return_value={}):
        rows = list(evidence.private_rows(omissions,{}))
    assert not omissions
    cases = [r for r in rows if r['source']=='case']
    measured = [r for r in cases if r['run_id']==prior.RUN]
    proposed = [r for r in cases if r['run_id']==prep.PREP]
    assert len(measured)==len(proposed)==384
    assert all(r['output'] and len(r['comparisons'])==8 and 'case' in r['coverage'] for r in measured)
    assert all(not r['output'] and 'case' not in r['coverage'] and not r.get('readouts') for r in proposed)
    q = prior.lines(prep.OUT/'questions.jsonl')
    assert prep.forecasts(q)==prior.lines(prep.OUT/'predictions.private.jsonl')
    src = prior.read(prep.OUT/'proposal.json')['analysis']['selection']['source_hashes']
    assert prep.identities()==src
    return dict(measured_cases=len(measured),retrospective_predictions_per_case=8,unmeasured_cases=len(proposed),
                measured_evidence_from_new_panel=0,prospective_predictions_reproduced=4*len(q),omissions=dict(omissions))


def online(token):
    client = Client(token_file=token)
    center = Center('https://server.ai2050.com',token)
    checks = {}
    for directory in (prior.OUT,prep.OUT):
        local_receipt = prior.read(directory/'server-receipt.json')
        run = local_receipt['run_id']
        path = '/api/test-archive/runs/'+run+'/receipt?verify=true'
        center.request(path,public=True,expected=401)
        remote = client.request('/runs/'+run+'/receipt?verify=true')
        assert remote['readback_verified'] and remote['receipt_sha256']==local_receipt['receipt_sha256']
        checks[run] = dict(receipt=remote['receipt_sha256'],artifacts=len(remote['artifacts']),
            evidence_status=remote['evidence_status'],anonymous_http=401)
    reference = prior.read(prior.ROOT/'tests/gpt5/result/fleet_release_1_0_51_recheck/private-cards.json')[0]
    path = '/api/fleet/tasks/'+reference['task_id']
    task = center.request(path)
    center.request(path,public=True,expected=404)
    linked = next(e for e in task['evidence'] if e['run_id']==reference['run_id'] and e['case_id']==reference['case_id'])
    parent = client.request('/runs/'+reference['run_id']+'/receipt?verify=true')
    assert parent['readback_verified'] and parent['receipt_sha256']==linked['receipt_sha']==reference['bound_receipt_sha256']
    center.request(linked['replay_url'],public=True,expected=401)
    view = center.request(linked['replay_url'],raw=True).decode('utf-8')
    files = {a['name']:a for a in parent['artifacts']}
    assert files[linked['replay_name']]['availability']=='uploaded'
    artifact_sha = files[linked['replay_name']]['sha256']
    assert hashlib.sha256(center.request('/api/test-archive/objects/'+artifact_sha,raw=True)).hexdigest()==artifact_sha
    assert reference['case_id'] in view and reference['model_snapshot'] in view
    return dict(archives=checks,goodfire_card=dict(task_id=task['task_id'],contract_id=task['contract_id'],status=task['status'],
        run_id=reference['run_id'],case_id=reference['case_id'],receipt=parent['receipt_sha256'],
        replay_object_sha256=files[linked['replay_name']]['sha256'],recomputations=len(task['recomputations']),
        conclusion=task['conclusion'],work_unit=task['work_unit'],evidence_status=parent['evidence_status'],
        anonymous_card_http=404,anonymous_replay_http=401))


def confirmation(folder, token):
    """Read the final receipt and independently count outcomes from the frozen predictions."""
    record = prior.OUT.parent/'routine'/folder
    work = prior.OUT.parent/'routine-work'/folder
    receipt = prior.read(record/'server-receipt.json')
    client = Client(token_file=token)
    remote = client.request('/runs/'+receipt['run_id']+'/receipt?verify=true')
    assert remote['run_id']==receipt['run_id'] and remote['receipt_sha256']==receipt['receipt_sha256']
    assert remote['readback_verified'] and remote['archive_state']=='server_verified'
    for obj in remote['artifacts']:
        assert obj['sha256']==file_sha(work/obj['name'])
    assert file_sha(work/'predictions.private.jsonl')==file_sha(prep.OUT/'predictions.private.jsonl')
    assert file_sha(work/'proposal.json')==file_sha(prep.OUT/'proposal.json')
    plan = prior.read(work/'protocol.json')
    original = prior.read(work/'proposal.json')
    assert plan['analysis']==original['analysis'] and plan['criteria']==original['criteria'] and plan['dataset']==original['dataset']
    result = prior.read(work/'conclusion.json')
    stored = prior.lines(work/'predictions.private.jsonl')
    preds = {r['case_id']:r for r in stored}
    cases = prior.lines(work/'case_results.jsonl')
    assert len({r['case_id'] for r in cases})==len(cases)==len(preds)==384
    assert len({r['family'] for r in cases})==96
    cap = Counter()
    for q in cases:
        assert q['input_sha256']==preds[q['case_id']]['input_sha256']
        cap[q['frame'],q['family']]+=1
    assert set(cap.values())=={4}
    frames = {}
    for f,frozen in result['frames'].items():
        frame = [r for r in cases if r['frame']==f]
        output = {}
        for method,metrics in frozen['methods'].items():
            error,confusion = [],Counter()
            exact=0
            for q in frame:
                pred = preds[q['case_id']]
                scores = pred['forecast'][method]
                estimate = max(zip(prior.COLORS,[0.,*scores[:2]]),key=lambda a:a[1])[0]
                actual = q['answer'].strip().removesuffix('色') if q['ended'] else ''
                if actual in prior.COLORS:
                    confusion[actual!='绿',estimate!='绿']+=1
                exact+=actual==estimate
                colour = pred['backup']
                error.append(abs(scores[prior.COLORS.index(colour)-1]-(q['color_scores'][colour]-q['color_scores']['绿'])))
            assert exact==metrics['exact_complete_color'] and abs(mean(error)-metrics['mae'])<1.e-10
            tp,fn = confusion[True,True],confusion[True,False]
            tn,fp = confusion[False,False],confusion[False,True]
            if min(tp+fn,tn+fp)>0:
                assert abs((tp/(tp+fn)+tn/(tn+fp))/2-metrics['balanced_accuracy'])<1.e-10
            output[method] = dict(actual_switch=tp+fn,detected_switch=tp,missed_switch=fn,false_switch=fp,
                                  actual_green=tn+fp,exact_color=exact)
        frames[f]=dict(n=len(frame),methods=output,gate=frozen['status'])
    rows = {(r['family'],r['status'],r['blue_role']):r for r in cases}
    margins=[]
    for family in {r['family'] for r in cases}:
        for role in ('C','N'):
            amt=[]
            for status in ('生效','失效'):
                r = rows[family,status,role]
                sc=r['color_scores']
                amt.append(sc[preds[r['case_id']]['backup']]-sc['绿'])
            margins.append(amt[1]-amt[0])
    pre = client.request('/runs/'+prep.PREP)
    measured = client.request('/runs/'+receipt['run_id'])
    assert measured['created'] > prior.read(work/'preparation-receipt.json')['verified_at'] > pre['created']
    doc = dict(run=receipt['run_id'],receipt=receipt['receipt_sha256'],evidence_status=receipt['evidence_status'],
        case_count=len(cases),families=96,artifacts_verified=len(remote['artifacts']),predictions_preceded_registration=True,
        forecast_sha256=file_sha(work/'predictions.private.jsonl'),passed=result['passed'],frames=frames,
        state_pairs=len(margins),backup_margin_increases=sum(m>0 for m in margins),invalid_status_correct=sum(
        r['correct'] for r in cases if r['status']=='失效'),behavior_total_correct=result['actual_behavior']['total_correct'],
        behavior_joint_correct=result['actual_behavior']['joint_correct'],original_behavior_gate=result['actual_behavior']['gate_passed'],
        model_snapshot=plan['acquisition']['model_snapshot'],resources=result['resources'])
    save(prep.OUT.parent/'status_margin_confirmation_v1/readback.json',doc)
    print('Verified prospective measurement,',receipt['run_id'],frames,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--token-file',type=Path)
    cli.add_argument('--confirmation',help='Existing routine record directory name')
    args = cli.parse_args()
    if args.confirmation:
        if not args.token_file or Path(args.confirmation).name!=args.confirmation:
            cli.error('confirmation needs a local routine record name and authorized archive readback')
        confirmation(args.confirmation,args.token_file)
        raise SystemExit(0)
    report = local()
    if args.token_file:
        report.update(online(args.token_file))
    save(QA/('verified-chain.json' if args.token_file else 'private-index-verification.json'),report)
    print('Verified local case joins and frozen predictions.', 'Center readback verified.' if args.token_file else '')
