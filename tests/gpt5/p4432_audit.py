"""Post-archive local integrity check. No new model-data analysis."""
import json,sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import save, file_sha, digest
from deploy.storage_policy import check_write
BASE=ROOT/'tests/gpt5/result'
D=BASE/'p4432'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def pending(w):
    p=read(w/'protocol.json')
    trace=BASE/'routine'/w.name
    review=read(trace/'review.json')
    assert review['returncode']==0 and review['archive_state']=='pending_upload'
    assert 'HTTP 507' in review['archive_error'] and (trace/'preflight.json').exists()
    assert not (w/'server-receipt.json').exists()
    con=read(w/'conclusion.json')
    parts=read(w/'archive-files.json')['files']
    files={v['path']:dict(bytes=(w/v['path']).stat().st_size,sha256=file_sha(w/v['path'])) for v in parts}
    assert files['test.py']['sha256']==p['entrypoint_sha256']
    assert files['questions.json']['sha256']==p['questions_file_sha256']==file_sha(D/'q14_chain2.questions.json')
    assert len(files)==9 and con['anchor_pass']
    return dict(tag='q14_chain2',run_id=review['server_run_id'],archive_state='pending_upload',
        error=review['archive_error'],evidence_status='local_preview_only',readback_verified=False,
        folder=w.relative_to(BASE).as_posix(),started=review['started_at'],elapsed=review['elapsed_seconds'],
        plan_sha256=digest(p),manifest_file_sha256=file_sha(w/'archive-files.json'),files=files,
        preflight=(trace/'preflight.json').relative_to(BASE).as_posix(),anchor=con['anchor_pass'],
        agreement=con['anchor_agreement'],rows=len(read(w/'questions.json')['cases']),
        bytes=sum(x['bytes'] for x in files.values()),cleanup_allowed=False,
        recovery='After storage recovery, run tools/archive_backlog.py retry --only '+w.name+' with the authorized token file. Use the same manifest. Verify receipt before registering q14-chain analysis.')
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
        con=read(w/'conclusion.json')
        row.update(anchor=con['anchor_pass'],agreement=con['anchor_agreement'],maxerr=con['anchor_max'],relative=con['anchor_rel'],
            rows=len(read(w/'questions.json')['cases']))
        row.update(started=review['started_at'],elapsed=review['elapsed_seconds'])
    else:row['source']=read(w/'reproducibility.json')['source']
    return row
def main():
    check_write(D,2**20)
    tags=[tag+'_'+stage+'1' for stage in ('cal','plain','note','address') for tag in ('q14','gem','glm')]+['q14_chain1','gem_focus1','gem_tag1','q14_chain2']
    records=[];duplicates=[];local=[]
    for tag in tags:
        if not (D/(tag+'.plan.json')).is_file():raise ValueError(tag)
        p=read(D/(tag+'.plan.json'))
        src=BASE/'routine-work'
        choices=[]
        for w in src.glob('run-*'):
            if (w/'protocol.json').is_file() and (w/'server-receipt.json').is_file() and read(w/'protocol.json')==p:
                choices.append(w)
        if not choices and tag=='q14_chain2' and '--preview' in sys.argv:
            w=src/'run-_gdmqv5s'
            assert read(w/'protocol.json')==p
            local.append(pending(w))
            continue
        if not choices and '--partial' in sys.argv:continue
        assert len(choices)==1,(tag,choices)
        w=choices[0]
        row=audit(tag,w)
        if tag=='q14_chain1':
            assert not row['anchor'] and row['agreement']==45/48
            row['excluded']='flat anchor agreement below 95%'
        records.append(row)
        print(tag,w.name,row['artifacts'],row['evidence_status'],flush=True)
        extra=D/(tag+'.questions.json')
        if extra.exists():
            assert extra.resolve().parent==D.resolve()
            assert file_sha(w/'questions.json')==file_sha(extra)==p['questions_file_sha256']
            duplicates.append(dict(path=extra.name,sha256=file_sha(extra),bytes=extra.stat().st_size,
                               preserved=(w/'questions.json').relative_to(BASE).as_posix(),run=row['run_id']))
    for tag in [tag+'-'+stage for stage in ('plain','note') for tag in ('q14','gem','glm')]+['q14-chain','q14-specificity','gem-measure']:
        if tag=='q14-chain' and local:continue
        if '--partial' in sys.argv and not (D/tag/'server-receipt.json').is_file():continue
        row=audit(tag,D/tag)
        src=next(r for r in records if r['run_id']==row['source'])
        assert read(BASE/src['folder']/'protocol.json')['acquisition']==read(D/tag/'protocol.json')['acquisition']
        if tag=='gem-measure':
            for parent in read(D/tag/'protocol.json')['analysis']['selection']['parents'].values():
                dep=next(r for r in records if r['run_id']==parent['source'])
                assert parent['manifest']==dep['manifest_sha256']
        if tag=='q14-chain':assert src['tag']=='q14_chain2'
        records.append(row)
    assert len(set(r['run_id'] for r in records))==len(records)
    timed=sorted([r for r in records+local if r.get('started')],key=lambda r:r['started'])
    for a,b in zip(timed,timed[1:]):
        assert (datetime.fromisoformat(b['started'])-datetime.fromisoformat(a['started'])).total_seconds()>=a['elapsed']-.5
    print('count',len(records),'artifacts',sum(x['artifacts'] for x in records),'bytes',sum(x['verified_bytes'] for x in records),'extra_bytes',sum(x['bytes'] for x in duplicates))
    if '--partial' in sys.argv:return
    assert len(records)==25-2*len(local)
    assert all(r['anchor'] for r in timed if not r.get('excluded'))
    print('rows',sum(r['rows'] for r in timed),'seconds',sum(r['elapsed'] for r in timed))
    if '--index' in sys.argv:
        save(D/'runs.json',records+local)
        if local:
            print('local-only',local[0]['bytes'])
            save(D/'pending-upload.json',local[0])
        return
    assert read(D/'runs.json')==records+local
    if local:assert read(D/'pending-upload.json')==local[0]
    save(D/'verified-runs.json',dict(checked=datetime.now().astimezone().isoformat(),records=records,
        local_preview='pending-upload.json' if local else None,
        files={n:file_sha(D/n) for n in ['atlas-data.js','exchange-atlas.html','exchange-summary.html','runs.json']},
        note='Local artifact hashes checked against verified server receipts. Independent scientific review pending.'))
    if duplicates and not (D/'staging-cleanup.json').exists():
        save(D/'staging-cleanup.json',dict(only_redundant_frozen_input_copies=duplicates))
if __name__=='__main__':main()
