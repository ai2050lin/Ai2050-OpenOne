"""Post-archive local integrity check. No new model-data analysis."""
import json,sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import save, file_sha, digest
from deploy.storage_policy import check_write
BASE=ROOT/'tests/gpt5/result'
D=BASE/'p4429'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def audit(tag,w):
    p=read(w/'protocol.json')
    r=read(w/'server-receipt.json')
    assert r['readback_verified'] and r['archive_state']=='server_verified'
    assert not r['missing_core_roles'] and r['plan_sha256']==digest(p)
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
        assert review['returncode']==0 and review['server_run_id']==r['run_id']
        assert read(trace/'server-receipt.json')==r
        row.update(started=review['started_at'],elapsed=review['elapsed_seconds'])
    else:row['source']=read(w/'reproducibility.json')['source']
    return row
def main():
    check_write(D,2**20)
    tags=['legacy_v1']+[tag+'_'+stage+'1' for stage in ('pilot','mech','nat','stress') for tag in ('glm','q4','q14')]
    records=[];duplicates=[]
    for tag in tags:
        if not (D/(tag+'.plan.json')).is_file():raise ValueError(tag)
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
        if extra.exists():
            assert extra.resolve().parent==D.resolve()
            assert file_sha(w/'questions.json')==file_sha(extra)==p['questions_file_sha256']
            duplicates.append(dict(path=extra.name,sha256=file_sha(extra),bytes=extra.stat().st_size,
                               preserved=(w/'questions.json').relative_to(BASE).as_posix(),run=row['run_id']))
    for tag in ['replay-v1']+[tag+'-'+stage for stage in ['heat','predict','compact','bias','matched'] for tag in ('glm','q4','q14')]:
        if '--partial' in sys.argv and not (D/tag/'server-receipt.json').is_file():continue
        row=audit(tag,D/tag)
        src=next(r for r in records if r['run_id']==row['source'])
        assert read(BASE/src['folder']/'protocol.json')['acquisition']==read(D/tag/'protocol.json')['acquisition']
        records.append(row)
    assert len(set(r['run_id'] for r in records))==len(records)
    timed=sorted([r for r in records if r.get('started')],key=lambda r:r['started'])
    for a,b in zip(timed,timed[1:]):
        assert (datetime.fromisoformat(b['started'])-datetime.fromisoformat(a['started'])).total_seconds()>=a['elapsed']-.5
    print('count',len(records),'artifacts',sum(x['artifacts'] for x in records),'bytes',sum(x['verified_bytes'] for x in records),'extra_bytes',sum(x['bytes'] for x in duplicates))
    if '--partial' in sys.argv:return
    assert len(records)==29
    save(D/'verified-runs.json',dict(checked=datetime.now().astimezone().isoformat(),records=records,
        files={n:file_sha(D/n) for n in ['atlas-data.js','coordinate-atlas.html','materials.jsonl']},
        note='Local artifact hashes checked against verified server receipts. Independent scientific review pending.'))
    if duplicates and not (D/'staging-cleanup.json').exists():
        save(D/'staging-cleanup.json',dict(only_redundant_frozen_input_copies=duplicates))
if __name__=='__main__':main()
