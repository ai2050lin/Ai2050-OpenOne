"""Post-archive local integrity check. No new model-data analysis."""
import json,sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import save, file_sha, digest
from deploy.storage_policy import check_write
BASE=ROOT/'tests/gpt5/result'
D=BASE/'p4434'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def audit(tag,w):
    p=read(w/'protocol.json')
    r=read(w/'server-receipt.json')
    failed=tag in ('q14_relay1','q14_restore1')
    assert r['readback_verified'] and r['archive_state']==('missing_artifacts' if failed else 'server_verified')
    assert r['missing_core_roles']==(['case_results','results'] if failed else []) and r['plan_sha256']==digest(p)
    assert file_sha(w/'test.py')==p['analysis']['code_sha256']
    assert file_sha(w/'questions.json')==p['dataset']['questions_file_sha256']
    verified=0
    for a in r['artifacts']:
        filename=(w/a['name']).resolve()
        assert w.resolve() in filename.parents and a['availability']=='uploaded'
        assert filename.stat().st_size==a['size'] and file_sha(filename)==a['sha256'],filename
        verified+=a['size']
    trace=w if w.parent==D else BASE/'routine'/w.name
    assert (trace/'preflight.json').exists()
    row={k:r[k] for k in ['run_id','manifest_sha256','plan_sha256','readback_verified','archive_state','evidence_status']}
    row.update(tag=tag,folder=w.relative_to(BASE).as_posix(),artifacts=len(r['artifacts']),verified_bytes=verified,
             preflight=(trace/'preflight.json').relative_to(BASE).as_posix(),model=p['acquisition']['model_id'])
    if w.parent!=D:
        review=read(trace/'review.json')
        assert review['returncode']==int(failed) and review['server_run_id']==r['run_id']
        assert read(trace/'server-receipt.json')==r
        row.update(started=review['started_at'],elapsed=review['elapsed_seconds'],returncode=review['returncode'],rows=p['dataset']['case_count'])
        if failed:
            assert not (w/'conclusion.json').exists()
        else:
            report=read(w/'conclusion.json')
            row.update({k:report[k] for k in ['anchor_pass','calibrated','gate'] if k in report})
    else:row['source']=read(w/'reproducibility.json')['source']
    return row
def main():
    check_write(D,2**20)
    tags=['q14_pilot1','gem_pilot1','glm_pilot1','q14_relay1','q14_relay2','q14_serial1','q14_cipher1','q14_restore1','q14_restore2','q14_key1']
    records=[];duplicates=[]
    for tag in tags:
        if not (D/(tag+'.plan.json')).is_file() and '--partial' in sys.argv:continue
        p=read(D/(tag+'.plan.json'))
        src=BASE/'routine-work'
        choices=[]
        for w in src.glob('run-*'):
            if (w/'protocol.json').is_file() and (w/'server-receipt.json').is_file() and read(w/'protocol.json')==p:
                choices.append(w)
        if not choices and '--partial' in sys.argv:continue
        assert len(choices)==1,(tag,choices)
        w=choices[0]
        row=audit(tag,w)
        records.append(row)
        print(tag,w.name,row['artifacts'],row['evidence_status'],flush=True)
        extra=D/(tag+'.questions.json')
        if extra.exists() and row['archive_state']=='server_verified':
            assert extra.resolve().parent==D.resolve()
            assert file_sha(w/'questions.json')==file_sha(extra)==p['questions_file_sha256']
            duplicates.append(dict(path=extra.name,sha256=file_sha(extra),bytes=extra.stat().st_size,
                               preserved=(w/'questions.json').relative_to(BASE).as_posix(),run=row['run_id']))
    for tag,source in [('q14-perm','q14_relay2'),('q14-slots','q14_serial1')]:
        row=audit(tag,D/tag)
        parent=next(x for x in records if x['tag']==source)
        assert row['source']==parent['run_id'] and read(D/tag/'protocol.json')['acquisition']==read(BASE/parent['folder']/'protocol.json')['acquisition']
        records.append(row)
    assert len(set(r['run_id'] for r in records))==len(records)
    for row in records:
        if row['tag']=='q14_restore1':
            log=(BASE/row['folder']/'output.log').read_text(encoding='utf8')
            assert 'GPU is leased' in log and 'allocated_MiB=' not in log
            row.update(lease_acquired=False)
    timed=sorted([r for r in records if r.get('started') and r.get('lease_acquired',True)],key=lambda r:r['started'])
    for a,b in zip(timed,timed[1:]):
        assert (datetime.fromisoformat(b['started'])-datetime.fromisoformat(a['started'])).total_seconds()>=a['elapsed']-.5
    print('count',len(records),'artifacts',sum(x['artifacts'] for x in records),'bytes',sum(x['verified_bytes'] for x in records),'extra_bytes',sum(x['bytes'] for x in duplicates))
    if '--partial' in sys.argv:return
    assert len(records)==12
    p1=read(D/'q14_relay1.plan.json');p2=read(D/'q14_relay2.plan.json')
    assert p1['criteria']==p2['criteria'] and p1['questions_file_sha256']==p2['questions_file_sha256']
    p1=read(D/'q14_restore1.plan.json');p2=read(D/'q14_restore2.plan.json')
    assert p1['criteria']==p2['criteria'] and p1['questions_file_sha256']==p2['questions_file_sha256']
    assert p1['entrypoint_sha256']==p2['entrypoint_sha256']
    for tag in ('q14_relay2','q14_serial1'):
        assert read(D/(tag+'.plan.json'))['analysis']['selection']['parameters']['parent']==records[0]['run_id']
    print('total GPU s',sum(x['elapsed'] for x in timed),'rows',sum(x['rows'] for x in timed))
    save(D/'verified-runs.json',dict(checked=datetime.now().astimezone().isoformat(),records=records,
        files={n:file_sha(D/n) for n in ['exchange-lab.html','exchange-data.js','history-comparison.html'] if (D/n).exists()},
        note='Receipt and local artifact checks only. Failed first relay and denied first lease excluded. Independent scientific review pending.'))
    if duplicates:
        if (D/'staging-cleanup.json').exists():
            assert all(x in duplicates for x in read(D/'staging-cleanup.json')['only_redundant_frozen_input_copies'])
        assert len(duplicates)==8
        save(D/'staging-cleanup.json',dict(only_redundant_frozen_input_copies=duplicates))
if __name__=='__main__':main()
