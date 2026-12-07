"""Run the corrected U16269 calibration, then only the unchanged confirmation if admissible."""
import argparse
from pathlib import Path
import shutil

import b39_role_confirm as confirm
import b39_role_dose_solver as solver
import b39_role_execute as execution
import b39_role_native as native
import b39_role_panel as panel
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest

PREVIOUS = execution.BASE/'calibration'
BASE = panel.OUT/'registered-execution-dose-v2'
RUN = 'q14-16269-roles-f16be295-dose-v2'
SOURCES = (Path(__file__), Path(solver.__file__))


def prepare(directory, client, rows):
    predecessor = panel.read(PREVIOUS/'conclusion.json')
    current = [r['input_sha256'] for r in rows]
    if current != [r['input_sha256'] for r in panel.lines(PREVIOUS/'questions.jsonl')]:
        raise ValueError('retry must reuse all 32 prior old calibration cases in order')
    previous_receipt = panel.read(PREVIOUS/'server-receipt.json')
    remote = client.request('/runs/'+previous_receipt['run_id']+'/receipt?verify=true')
    if (predecessor['technical_gate_passed'] or not remote['readback_verified']
            or remote['receipt_sha256'] != previous_receipt['receipt_sha256']
            or not any(item['name']=='conclusion.json' and item['sha256']==panel.file_sha(PREVIOUS/'conclusion.json')
                       for item in remote['artifacts'])):
        raise ValueError('previous technical calibration receipt mismatch')
    files = [*SOURCES, Path(execution.__file__), Path(native.__file__), Path(confirm.__file__),
             Path(panel.__file__), Path(execution.scorer.__file__), execution.HERE/'c022_bounded_bf16_reader.py',
             panel.ROOT/'tests/glm5/kv_bf_q14.py', panel.DESIGN]
    plan, sources, runtime = execution.plan_for('calibration',rows,files)
    plan['title'] = 'B39/U16269 开放旧题 · BF16 实际剂量反求校准'
    plan['dataset']['revision'] = 'calibration-dose-inverse-v2'
    plan['acquisition']['generation']['dose_matching'] = {
        'native_unit': 'frozen 16 candidates, both activation signs, actual BF16 norm brackets from zero; '
                       '0.5, 1.5, 3, 6 times nominal, 16 bisections, 3 adjacent representable values',
        'residual_rotation': 'same seed first, up to 7 prespecified reserve directions; 0.005 through 1.5',
        'dose_relative_tolerance': .05, 'rotation_absolute_cosine': .10,
    }
    plan['analysis']['method_version'] = RUN
    plan['analysis']['selection']['previous_failed_receipt'] = remote['receipt_sha256']
    plan['analysis']['selection']['same_material_and_gates'] = True
    directory.mkdir(parents=True, exist_ok=False)
    save(directory/'protocol.json',plan)
    save(directory/'reproducibility.json',{'sources':sources,'runtime':runtime})
    save(directory/'parent-receipts.json', {'failed_calibration':remote['receipt_sha256'],
                                            'open_source':execution.parent_identity(client)['receipt_sha256']})
    panel.atomic(directory/'questions.jsonl',b''.join(panel.canonical(q) for q in rows))
    for file in files:
        shutil.copyfile(file,directory/file.name)
    check = client.preflight(plan)
    save(directory/'preflight.json',check)
    if any({'same_acquisition_key','same_analysis_key'}.intersection(item['reasons']) for item in check['matches']):
        raise ValueError('corrected acquisition is already registered')
    run_id = RUN+'-calibration'
    reg = client.start(check,run_id,'recapture','使用同一批开放旧题重新校准实际 BF16 剂量；旧搜索失配；保留 5% 实际误差与 90% 联合门。',
                       previous_receipt['run_id'])
    if reg['id']!=run_id or reg['state']!='running' or reg['plan_sha']!=digest(plan):
        raise ValueError('center did not register the corrected calibration')
    save(directory/'registration.json',reg)
    print(f'corrected calibration registered {run_id}; matches={len(check["matches"])}',flush=True)
    return run_id


def annotate(directory, result):
    captured = panel.lines(directory/'case_results.jsonl')
    old = {r['case_id']:r for r in panel.lines(PREVIOUS/'case_results.jsonl')}
    failures = [r for r in captured if not old[r['case_id']]['controls']['matched_unit']['passed']]
    matched = [r for r in failures if r['controls']['matched_unit']['passed']]
    outside_old = [r for r in matched if r['controls']['matched_unit']['selection']['direction']!='toward'
                   or r['controls']['matched_unit']['selection']['multiplier']<.5
                   or r['controls']['matched_unit']['selection']['multiplier']>1.5]
    too_high_at_half = [r for r in matched
                       if (r['controls']['matched_unit']['selection'].get('original_half_toward_dose') or 0)
                       > 1.05*r['target_dose']]
    result['previously_unmatched'] = {
        'available':len(failures), 'now_matched':len(matched),
        'solution_outside_old_scale_or_sign':len(outside_old),
        'selected_control_overshoots_at_old_lower_bound':len(too_high_at_half),
        'unchanged_target_output_dose':sum(abs(r['target_dose']-old[r['case_id']]['target_dose'])<1e-7 for r in failures),
    }
    return result


def calibration():
    client = execution.connection()
    directory = panel.check_write(BASE/'calibration',2*2**30,operation='修订实际剂量校准')
    rows = execution.old_panel()
    if directory.exists() and (directory/'registration.json').exists():
        reg = panel.read(directory/'registration.json')
        if (directory/'conclusion.json').exists() or client.request('/runs/'+reg['id']).get('state')!='running':
            raise ValueError('completed calibration cannot be restarted')
        run_id = reg['id']
    else:
        run_id = prepare(directory,client,rows)
    try:
        result = annotate(directory,execution.calibrate(directory,rows))
        status = 'completed' if result['technical_gate_passed'] else 'failed'
    except Exception as exc:
        status = 'failed'
        result = dict(technical_gate_passed=False,error_type=type(exc).__name__,error=str(exc),
                      scientific_scores_computed=False)
        if not (directory/'case_results.jsonl').exists():
            panel.atomic(directory/'case_results.jsonl',b'')
        if not (directory/'worker.log').exists():
            panel.atomic(directory/'worker.log',(str(exc)+'\n').encode())
    save(directory/'conclusion.json',result)
    execution.receipt(client,directory,run_id,status,{'technical_gate_passed':result['technical_gate_passed'],
                                                       'scientific_scores_computed':False,
                                                       'old_cases_only':True,'error':result.get('error')})
    print(result,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('calibration','natural','native'))
    stage = cli.parse_args().stage
    native.choose_units = solver.choose_units
    native.choose_rotation = solver.choose_rotation
    if stage=='calibration':
        calibration()
    else:
        execution.BASE, execution.EXPID = BASE,RUN
        confirm.SUPPLEMENT_SOURCES = SOURCES
        confirm.execute(stage)
