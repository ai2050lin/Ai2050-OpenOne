"""Post-archive local integrity check. No new model-data analysis."""
import json,sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import save, file_sha, digest
from deploy.storage_policy import check_write
BASE=ROOT/'tests/gpt5/result'
D=BASE/'p4433'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def audit(tag,w):
    p=read(w/'protocol.json')
    r=read(w/'server-receipt.json')
    failed=tag=='q14_pilot1'
    assert r['readback_verified'] and r['archive_state']==('missing_artifacts' if failed else 'server_verified')
    assert r['missing_core_roles']==(['results'] if failed else []) and r['plan_sha256']==digest(p)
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
            row['local_only']={'file':'path.npz','sha256':file_sha(w/'path.npz'),'bytes':(w/'path.npz').stat().st_size}
        else:
            report=read(w/'conclusion.json')
            row.update({k:report[k] for k in ['anchor_pass','calibrated','gate'] if k in report})
    else:row['source']=read(w/'reproducibility.json')['source']
    return row
def main():
    check_write(D,2**20)
    tags=['q14_pilot1','q14_pilot2','q14_unit2','q14_transfer1','gem_transfer1','glm_transfer1','q14_generate1']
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
        if extra.exists() and tag!='q14_pilot1':
            assert extra.resolve().parent==D.resolve()
            assert file_sha(w/'questions.json')==file_sha(extra)==p['questions_file_sha256']
            duplicates.append(dict(path=extra.name,sha256=file_sha(extra),bytes=extra.stat().st_size,
                               preserved=(w/'questions.json').relative_to(BASE).as_posix(),run=row['run_id']))
    for tag in ['q14-bias','q14-prior','q14-readout','q14-notes']:
        if '--partial' in sys.argv and not (D/tag/'server-receipt.json').is_file():continue
        row=audit(tag,D/tag)
        src=BASE/'routine-work'/dict([('q14-prior','run-gknkd01v'),('q14-notes','run-elhq0r6v')]).get(tag,'run-adxmbft6')
        par=read(src/'server-receipt.json')
        assert par['archive_state']=='server_verified' and par['readback_verified']
        assert row['source']==par['run_id']
        assert read(src/'protocol.json')['acquisition']==read(D/tag/'protocol.json')['acquisition']
        assert not read(D/tag/'conclusion.json').get('error')
        records.append(row)
    assert len(set(r['run_id'] for r in records))==len(records)
    timed=sorted([r for r in records if r.get('started')],key=lambda r:r['started'])
    for a,b in zip(timed,timed[1:]):
        assert (datetime.fromisoformat(b['started'])-datetime.fromisoformat(a['started'])).total_seconds()>=a['elapsed']-.5
    print('count',len(records),'artifacts',sum(x['artifacts'] for x in records),'bytes',sum(x['verified_bytes'] for x in records),'extra_bytes',sum(x['bytes'] for x in duplicates))
    if '--partial' in sys.argv:return
    assert len(records)==11
    print('total GPU s',sum(x['elapsed'] for x in timed),'rows',sum(x['rows'] for x in timed))
    save(D/'verified-runs.json',dict(checked=datetime.now().astimezone().isoformat(),records=records,
        files={n:file_sha(D/n) for n in ['before-unit-result.json','binding-review.html','binding-data.js','color-effects.html'] if (D/n).exists()},
        note='Receipt and local artifact checks only. Failed pilot excluded. Independent scientific review pending.'))
    if duplicates and not (D/'staging-cleanup.json').exists():
        save(D/'staging-cleanup.json',dict(only_redundant_frozen_input_copies=duplicates))
if __name__=='__main__':main()
