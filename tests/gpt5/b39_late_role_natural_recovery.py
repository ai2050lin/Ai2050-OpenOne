"""Archive the completed late-role capture after a competing monitor finalized it early."""

from pathlib import Path
import shutil
from zipfile import ZipFile

import b39_late_role_natural as natural
import b39_role_execute as execution
import b39_role_panel as panel
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest


def recover():
    source = natural.ARCHIVE
    dest = natural.ROOT/'verified-natural-score'
    client = execution.connection()
    plan = panel.read(source/'protocol.json')
    result = panel.read(source/'conclusion.json')
    reg = panel.read(source/'registration.json')
    run_id = reg['id']
    _, questions, freeze = natural.prepared()
    finished = panel.read(natural.WORK/'natural-done.json')
    if (not result['executed_to_completion'] or result['cases'] != len(questions)
            or finished['freeze_sha256'] != freeze or finished['server_run_id'] != run_id):
        raise ValueError('completed output does not belong to the frozen original acquisition')
    previous = client.request('/runs/'+run_id+'/receipt?verify=true')
    current = client.request('/runs/'+run_id)
    if current['state'] != 'failed' or not previous['readback_verified']:
        raise ValueError('recovery requires the verified failed-status original finalization')

    bundle_names = {m['path'] for m in panel.read(source/'artifacts.json')['files'] if m['role']=='native_field'}
    if len(bundle_names) != 16 or len(finished['chunks']) != 256:
        raise ValueError('full 1024-case bundle set is unavailable')
    done = {r['index']:r for r in finished['chunks']}
    found = set()
    for name in sorted(bundle_names):
        with ZipFile(source/name) as pack:
            for member in (m for m in pack.namelist() if m.endswith('.sha.json')):
                stem = member.removesuffix('.sha.json')
                j = int(stem.rsplit('-',1)[-1])
                if (j in found or panel.sha(pack.read(stem+'.json'))!=done[j]['records']
                        or panel.sha(pack.read(stem+'.npz'))!=done[j]['scores']):
                    raise ValueError('raw bundle changed')
                found.add(j)
    if found != set(range(256)):
        raise ValueError('bundle does not cover all completed chunks')

    dest = panel.check_write(dest, 30*2**20,operation='恢复已完成的后置身份自然评分')
    dest.mkdir(exist_ok=True)
    if not (dest/'early-source-receipt.json').exists():
        save(dest/'early-source-receipt.json',previous)
    retained = {a['name']:a['sha256'] for a in previous['artifacts']}
    if (not bundle_names.issubset(retained) or retained.get('conclusion.json') != panel.file_sha(source/'conclusion.json')):
        previous = client.submit(run_id,source/'artifacts.json','failed',
                     '并发监视器遇 GPU 租约而提前结案，原结案状态保留。实际持有租约的同一登记进程随后完成全部 1024 题。'
                     '此修订补入 256 个校验通过的分片和完整逐题结果，无新模型前向或锁箱开封。',
                     parent_manifest_sha=previous['manifest_sha256'])
    if not previous['readback_verified'] or previous['archive_state'] != 'server_verified':
        raise ValueError('source capture recovery not verified')
    save(dest/'capture-revision-receipt.json',previous)

    own = Path(__file__)
    scoring_file = Path(natural.__file__)
    source_hashes = {'recovery':panel.file_sha(own),'frozen_scoring':panel.file_sha(scoring_file)}
    method = 'b39-u16269-late-role-natural-v1-score-recovery'
    analysis = plan['analysis'] | dict(method_version=method,code_sha256=digest(source_hashes),
        scoring_sha256=source_hashes['frozen_scoring'],selection=plan['analysis']['selection'] | dict(
            from_source=run_id, source_receipt_sha256=previous['receipt_sha256'], scoring_unchanged=True))
    replay = plan | dict(title='B39/U16269 后置身份自然实验 · 完整逐题评分归档恢复',analysis=analysis)
    save(dest/'protocol.json',replay)
    verify_id = run_id+'-score-recovery'
    if (dest/'registration.json').exists():
        r = panel.read(dest/'registration.json')
    else:
        checked = client.preflight(replay)
        save(dest/'preflight.json',checked)
        if checked['acquisition_key']!=reg['acquisition_key']:
            raise ValueError('replay altered the acquisition identity')
        r = client.start(checked,verify_id,'analysis_only','从已读回校验的完整后置身份前向逐题复算同一评分；无新增前向。',run_id)
        save(dest/'registration.json',r)
    if r['id']!=verify_id or r['plan_sha']!=digest(replay):
        raise ValueError('score recovery registration differs')
    for file in (own,scoring_file,natural.material.DESIGN,source/'questions.jsonl',source/'case_results.jsonl'):
        shutil.copyfile(file,dest/file.name)
    # Run the original decision code on the archived score inputs without any model calls.
    natural.ARCHIVE = dest
    records = {rec['case_id']:rec for rec in panel.lines(source/'case_results.jsonl')}
    if len(records)!=len(questions) or any(records[q['case_id']]['input_sha256']!=q['input_sha256'] for q in questions):
        raise ValueError('archived score inputs differ from frozen questions')
    recomputed = natural.score(questions,records)
    if any(result[k]!=value for k,value in recomputed.items()):
        raise ValueError('the original frozen natural score failed exact reproduction')
    save(dest/'conclusion.json',result | dict(recovered_score_verified=True, original_score_source=run_id))
    save(dest/'reproducibility.json',dict(source_hashes=source_hashes,original_archive_status='failed',
          source_capture_receipt=previous['receipt_sha256'],model_forwards_in_recovery=0,old_lockbox_access=False))
    panel.atomic(dest/'worker.log',b'Read and verified 256 raw shards; matched 1024 prompt hashes; reproduced the frozen score on CPU.\n')
    execution.receipt(client,dest,verify_id,'completed',dict(cases=len(questions),old_lockbox_access=False,
                      source_capture_receipt=previous['receipt_sha256'],model_forwards_in_recovery=0))


if __name__ == '__main__':
    recover()
