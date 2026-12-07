"""Re-score the completed Phase 3607 acquisition after a JSON serialization failure."""

from pathlib import Path
import shutil

from run_colour_lab_site_capture import (
    BASE, CENTER, PREFIX, TOKEN_FILE, Center, Client, GpuLease, archive_stage, assert_closed, checked_dir,
    digest, file_sha, read, save, score, validate_plan,
)


def main():
    center,archive = Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    work = checked_dir(BASE,128*2**20,operation='Phase 3607 CPU 评分恢复')
    parent, output = work/'observation',work/'observation-score-recovery'
    run_id = PREFIX+'observation-score-recovery'
    with GpuLease(work/'phase3607-execution.lock'):
        if (output/'stage-status.json').is_file():
            if not (output/'readback.json').is_file():
                archive_stage(center,archive,output)
            return
        center.request('/api/test-archive/runs/'+run_id,expected=404)
        run = PREFIX+'observation'
        status = read(parent/'stage-status.json')
        if status['run_id']!=run or not status['reason'].startswith('CPU scoring TypeError:'):
            raise ValueError('Only the observed CPU serialization failure is eligible')
        receipt = archive.request('/runs/'+run+'/receipt?verify=true')
        if (receipt['archive_state']!='server_verified' or not receipt['readback_verified']
                or receipt['receipt_sha256']!=read(parent/'readback.json')['receipt_sha256']):
            raise ValueError('Complete private acquisition readback is required')
        refs = {r['name']:r['sha256'] for r in receipt['artifacts']}
        names = ['questions.jsonl','native-field.npz','native-answers.json','worker.log','frozen-coordinates.json',
                 'verified-model-snapshot.json','run-permit.json','protocol.json','greedy-progress.json']
        if any(file_sha(parent/name)!=refs[name] for name in names):
            raise ValueError('Saved raw input or output differs from the original acquisition')
        scorer = Path(__file__).with_name('colour_lab_site_capture_score.py')
        original = read(parent/'protocol.json')
        source = {'run':run,'receipt_sha256':receipt['receipt_sha256'],'artifacts':{name:refs[name] for name in names},
                  'failure':status['reason'],'new_gpu_seconds':0}
        plan = original|{'title':'真实属性词位置补采 · 读回原场的 CPU 评分恢复'}
        plan['analysis'] = original['analysis']|{'method_version':run_id,'code_sha256':file_sha(Path(__file__)),
            'scoring_sha256':file_sha(scorer),'selection':original['analysis']['selection']|{'recovery':source}}
        validate_plan(plan)
        preflight = archive.preflight(plan)
        if any('same_analysis_key' in r['reasons'] for r in preflight['matches']) or not any(
                r['run_id']==run and 'same_acquisition_key' in r['reasons'] for r in preflight['matches']):
            raise ValueError('Exact acquisition lineage or analysis de-duplication failed')
        output.mkdir(exist_ok=False)
        for name in names:
            shutil.copyfile(parent/name,output/('parent-protocol.json' if name=='protocol.json' else name))
        for path in (Path(__file__),scorer,Path(__file__).with_name('colour_coordinates_reuse.py')):
            shutil.copyfile(path,output/path.name)
        save(output/'protocol.json',plan)
        save(output/'preflight.json',preflight)
        save(output/'source-verification.json',source)
        registration = archive.start(preflight,run_id,'analysis_only',
            '复用全部 192 条真实原场，修复评分写盘的 NumPy 布尔值类型，门槛和指标保持冻结，GPU 不重跑。',run)
        if registration['plan_sha']!=digest(plan):
            raise ValueError('Registered recovery plan differs')
        save(output/'registration.json',registration)
        recovered = {'run_id':run_id,'status':'completed','reason':None,'worker_wall_seconds_upper_bound_on_gpu':0}
        try:
            score(output,'observation')
        except Exception as exc:
            recovered.update(status='failed',reason=f'CPU recovery {type(exc).__name__}: {exc}')
            save(output/'conclusion.json',{'failure':recovered['reason']})
            if not (output/'case_results.json').exists():
                save(output/'case_results.json',{'failure':recovered['reason']})
        save(output/'stage-status.json',recovered)
        print(recovered,flush=True)
        archive_stage(center,archive,output)


if __name__=='__main__':
    main()
