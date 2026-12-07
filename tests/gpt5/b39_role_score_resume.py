"""Repair a NumPy scalar JSON error on archived U16269 captures without model calls."""
import argparse
from pathlib import Path
import shutil

import b39_role_execute as execution
import b39_role_panel as panel
import b39_role_score as scoring
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest

ROOT = panel.OUT/'registered-execution-dose-v2'
SOURCE = ROOT/'confirm-natural'
DESTINATION = ROOT/'confirm-natural-score-recovery'
RUN_ID = 'q14-16269-roles-f16be295-dose-v2-natural-score-json'


def builtin_predicates():
    # The original operation still decides every threshold; cast only its scalar return type.
    predicate = scoring.in_region
    scoring.in_region = lambda value, limits: bool(predicate(value, limits))


def compensate():
    own = Path(__file__)
    original = panel.read(SOURCE/'conclusion.json')
    if original.get('executed_to_completion') or 'not JSON serializable' not in original.get('error',''):
        raise ValueError('this adapter is for a complete capture with only the registered serialization failure')
    registration = panel.read(SOURCE/'registration.json')
    results = panel.OUT/'confirm-run'
    capture = panel.read(results/'natural-done.json')
    if (capture['server_run_id']!=registration['id'] or capture['split']!='confirm'
            or len(capture['chunks'])!=160):
        raise ValueError('source CUDA acquisition is incomplete or does not belong to confirmation')
    archive = execution.connection()
    receipt = archive.request('/runs/'+registration['id']+'/receipt?verify=true')
    if not receipt['readback_verified']:
        raise ValueError('captured CUDA objects did not read back from the center')
    for item in receipt['artifacts']:
        if panel.file_sha(SOURCE/item['name'])!=item['sha256']:
            raise ValueError('capture source object differs from its verified receipt')
    prior = panel.read(SOURCE/'protocol.json')
    if prior['acquisition']['inputs_sha256']!=digest(
            [row['input_ids'] for row in panel.panel_for_read(panel.OUT,'confirm')]):
        raise ValueError('the frozen confirmation inputs differ')
    adapter = panel.file_sha(own)
    unchanged_score = panel.file_sha(Path(scoring.__file__))
    tail = prior['analysis'] | {
        'method_version':RUN_ID,
        'code_sha256':digest([unchanged_score,adapter]),
        'scoring_sha256':digest([unchanged_score,adapter,'native logical scalars converted at serialization']),
        'selection':prior['analysis']['selection']|{'source_run':registration['id'],
            'source_receipt':receipt['receipt_sha256'],'decision_rule_unchanged':True},
        'required_artifact_roles':list(execution.CORE)+['native_field'],
    }
    plan = prior | {'title':'B39/U16269 冻结确认集自然评分的 JSON 修复复算','analysis':tail}
    destination = panel.check_write(DESTINATION,20*2**20,operation='U16269 已有确认原场复算')
    destination.mkdir(exist_ok=False)
    save(destination/'protocol.json',plan)
    save(destination/'reproducibility.json',{'source_receipt':receipt['receipt_sha256'],
        'source_capture_sha256':panel.file_sha(results/'natural-done.json'),
        'adapter_sha256':adapter,'original_scoring_sha256':unchanged_score,'new_model_forwards':0,
        'lockbox_access':False})
    for f in (own,Path(scoring.__file__),Path(panel.__file__),panel.DESIGN):
        shutil.copyfile(f,destination/f.name)
    shutil.copyfile(panel.OUT/'confirm.jsonl',destination/'questions.jsonl')
    checked = archive.preflight(plan)
    save(destination/'preflight.json',checked)
    if checked['acquisition_key']!=registration['acquisition_key']:
        raise ValueError('the CPU adapter changed the acquisition key')
    reg = archive.start(checked,RUN_ID,'analysis_only',
                        '已完成确认集原场；只把冻结条件函数的 NumPy 布尔转换成 Python 布尔，恢复同一科学评分。',
                        registration['id'])
    save(destination/'registration.json',reg)
    if reg['id']!=RUN_ID or reg['state']!='running':
        raise ValueError('analysis-only registration differs')
    original_rows = panel.panel_for_read(panel.OUT,'confirm')
    builtin_predicates()
    scoring.score(panel.OUT,'confirm','natural',None)
    conclusion = panel.read(results/'natural-score.json')
    captured, _ = scoring.read_captures(results,'natural',conclusion['freeze_sha256'],'confirm',
                                      original_rows,panel.verified_manifest()['answers'])
    records = [dict(captured[row['case_id']], family=row['family'], frame=row['frame']) for row in original_rows]
    panel.atomic(destination/'case_results.jsonl',b''.join(panel.canonical(row) for row in records))
    save(destination/'conclusion.json',conclusion)
    panel.atomic(destination/'worker.log',b'CPU-only serialization adapter. No model forward. No lockbox access.\n')
    execution.receipt(archive,destination,RUN_ID,'completed',{'natural_gate':conclusion['natural']['passed'],
                     'rows':len(records),'model_forwards':0,'decision_rule_unchanged':True,'lockbox_access':False})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    compensate()
