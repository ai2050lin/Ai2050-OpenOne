"""Re-execute the frozen secondary scorer and preserve a dated recovery log in its archive."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
import congeneric_flower_order_audit as audit
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha

def run(token):
    c=Client(token_file=token)
    base=audit.DEST;record=audit.read(base/'closeout.json');subject=record['run'];prior=c.request('/runs/'+subject+'/receipt?verify=true')
    assert prior['readback_verified'] and prior['missing_core_roles']==['log']
    assert file_sha(base/'test.py')==file_sha(audit.ENTRY)==audit.read(base/'protocol.json')['entrypoint_sha256']
    w=ROOT/'tests/gpt5/result/routine-work/run-5pdupgy3'
    recovery=checked_dir(base/'runtime-recovery',8*2**20,operation='补全冻结复算的运行日志')
    source=audit.read(base/'history.json')['parent']
    verify=c.request('/runs/'+source+'/receipt?verify=true')
    assert verify['readback_verified']
    for name in ('case_results.jsonl','questions.jsonl'):
        assert file_sha(w/name)==next(a['sha256'] for a in verify['artifacts'] if a['name']==name)
    with (base/'scoring-recovery.log').open('w',encoding='utf8') as log,redirect_stdout(log):
        def report(s):print(datetime.now(timezone.utc).isoformat(),s,flush=True)
        report('Same-machine exact CPU re-execution; original archived run lacks its standard log. This is a newly dated verification.')
        report('parent='+source+' script='+file_sha(audit.ENTRY))
        audit.DEST=recovery
        try:result=audit.measure(w)
        finally:audit.DEST=base
        original=audit.read(base/'conclusion.json')
        assert all(original[k]==v for k,v in result.items())
        assert file_sha(base/'case_results.jsonl')==file_sha(recovery/'case_results.jsonl')
        report('All summary values and family rows match; frozen case results sha256='+file_sha(base/'case_results.jsonl'))
    spec=audit.read(base/'manifest.json');spec['files'].append(dict(path='scoring-recovery.log',role='log',retention='core'))
    save(base/'manifest-log-revision.json',spec)
    receipt=c.submit(subject,base/'manifest-log-revision.json','completed','同属花色序位分析；补存同机冻结复算的真实日志，逐属结果与原版本完全一致。',prior['manifest_sha256'])
    assert receipt['readback_verified'] and not receipt['missing_core_roles']
    for a in receipt['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=120) as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(base/a['name'])
    save(base/'runtime-recovery.json',dict(old=prior['receipt_sha256'],new=receipt['receipt_sha256'],items=len(receipt['artifacts']),evidence=receipt['evidence_status'],missing=receipt['missing_core_roles']))
    assert file_sha(recovery/'case_results.jsonl')==file_sha(base/'case_results.jsonl')
    (recovery/'case_results.jsonl').unlink();recovery.rmdir()
    print(subject,receipt['receipt_sha256'])

if __name__=='__main__':run(sys.argv[1])
