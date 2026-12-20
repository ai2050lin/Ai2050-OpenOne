"""Post-archive local integrity check. No new model-data analysis."""
import json,sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import save, file_sha, digest
from deploy.storage_policy import check_write
BASE=ROOT/'tests/gpt5/result'
D=BASE/'p4431'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def audit(tag,w):
    p=read(w/'protocol.json')
    r=read(w/'server-receipt.json')
    incomplete=(tag=='q4_path1')
    assert r['readback_verified'] and r['archive_state']==('missing_artifacts' if incomplete else 'server_verified')
    assert set(r['missing_core_roles'])==({'case_results','results'} if incomplete else set())
    assert r['plan_sha256']==digest(p)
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
        assert review['returncode']==int(incomplete) and review['server_run_id']==r['run_id']
        if incomplete:row.update(failed=True,missing=r['missing_core_roles'])
        assert read(trace/'server-receipt.json')==r
        row.update(started=review['started_at'],elapsed=review['elapsed_seconds'])
    else:row['source']=read(w/'reproducibility.json')['source']
    return row
def main():
    check_write(D,2**20)
    tags=['q4_path1','q14_steps1']+[tag+'_'+stage+('2' if stage=='path' else '1') for stage in ('pilot','grid','ops','path','scale') for tag in ('glm','q4','q14')]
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
        if row.get('failed'):
            records.append(row)
            continue
        outcome=read(w/'conclusion.json')
        assert outcome['model']==row['model']
        row.update(anchor_pass=outcome['anchor_pass'],anchor_agreement=outcome['anchor_agreement'],
                   anchor_rel=outcome['anchor_rel'],cases=p['dataset']['case_count'])
        if 'path' in tag:
            assert outcome['restored'] and outcome['recompose']<.025
        records.append(row)
        print(tag,w.name,row['artifacts'],row['evidence_status'],flush=True)
        extra=D/(tag+'.questions.json')
        if extra.exists():
            assert extra.resolve().parent==D.resolve()
            assert file_sha(w/'questions.json')==file_sha(extra)==p['questions_file_sha256']
            duplicates.append(dict(path=extra.name,sha256=file_sha(extra),bytes=extra.stat().st_size,
                               preserved=(w/'questions.json').relative_to(BASE).as_posix(),run=row['run_id']))
            if tag in ('glm_path2','q14_path2'):
                unused=D/(tag[:-1]+'1.questions.json')
                if unused.is_file():
                    assert unused.resolve().parent==D.resolve() and file_sha(unused)==file_sha(extra)
                    duplicates.append(dict(duplicates[-1],path=unused.name))
    for tag in [tag+'-grid' for tag in ('glm','glmv2','q4','q14')]+[tag+'-'+s for tag in ('glm','q4','q14') for s in ('ops','scale')]:
        if '--partial' in sys.argv and not (D/tag/'server-receipt.json').is_file():continue
        row=audit(tag,D/tag)
        src=next(r for r in records if r['run_id']==row['source'])
        assert read(BASE/src['folder']/'protocol.json')['acquisition']==read(D/tag/'protocol.json')['acquisition']
        if tag=='glm-grid':
            assert read(D/tag/'conclusion.json')['status']=='failed'
            row['failed']=True
        elif tag.endswith('grid'):
            assert read(D/tag/'conclusion.json')['aggregate']=={k:read(BASE/src['folder']/'conclusion.json')['metrics']['all'][k] for k in ('j4','all6')}
        elif tag.endswith('scale'):
            counts=read(D/tag/'conclusion.json')['counts']
            raw=read(BASE/src['folder']/'conclusion.json')['metrics']['lock3']
            for group,label in [('same_attribute','same_attribute_other_part'),('same_part','other_attribute_same_part'),('neither','other_attribute_other_part')]:
                c=counts['lock3_'+group]
                assert [c.get('correct_correct',0)+c.get('wrong_correct',0),sum(c.values())]==raw[label][:2]
        else:
            counts=read(D/tag/'conclusion.json')['counts']
            for op in ('SS','TT','ST','TS'):
                assert counts['lock_all_'+op].get('correct',0)==read(BASE/src['folder']/'conclusion.json')['counts']['lock_triple_'+op][0]
        records.append(row)
    assert len(set(r['run_id'] for r in records))==len(records)
    timed=sorted([r for r in records if r.get('started')],key=lambda r:r['started'])
    for a,b in zip(timed,timed[1:]):
        assert (datetime.fromisoformat(b['started'])-datetime.fromisoformat(a['started'])).total_seconds()>=a['elapsed']-.5
    print('count',len(records),'artifacts',sum(x['artifacts'] for x in records),'bytes',sum(x['verified_bytes'] for x in records),'extra_bytes',sum(x['bytes'] for x in duplicates))
    if '--partial' in sys.argv:return
    assert len(records)==27
    if '--index' in sys.argv:
        save(D/'runs.json',records)
        return
    save(D/'verified-runs.json',dict(checked=datetime.now().astimezone().isoformat(),records=records,
        files={n:file_sha(D/n) for n in ['coordinate-atlas.html','atlas-data.js','summary.json']},
        note='Local artifact hashes checked against verified server receipts. Independent scientific review pending.'))
    if duplicates and not (D/'staging-cleanup.json').exists():
        save(D/'staging-cleanup.json',dict(only_redundant_frozen_input_copies=duplicates))
if __name__=='__main__':main()
