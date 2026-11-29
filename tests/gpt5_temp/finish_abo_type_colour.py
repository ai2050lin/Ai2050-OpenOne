"""Resume the frozen run after NumPy's integer result failed JSON serialization."""
import gzip
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from urllib.request import Request
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from abo_colour_material import OUT,PARENT
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest,file_sha

def close(token):
    w=OUT/'analysis';p=json.loads((w/'protocol.json').read_bytes());assert file_sha(w/'test.py')==p['entrypoint_sha256']
    assert file_sha(OUT/'abo-listings.tar')==p['dataset']['content_sha256']
    assert file_sha(w/'questions.jsonl.gz')==p['dataset']['split_manifest_sha256']
    src=json.loads((w/'source.json').read_bytes());parent=json.loads((w/'history.json').read_bytes())['parent']
    rid='abo-color-'+digest(p)[:22];c=Client(token_file=token);rr=c.request('/runs/'+rid)
    assert rr['plan_sha']==digest(p) and rr['state']=='running'
    with gzip.open(w/'questions.jsonl.gz','rt',encoding='utf8') as f:questions=[json.loads(line) for line in f]
    spec=importlib.util.spec_from_file_location('abo_frozen',w/'test.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tmp=checked_dir(w/'serialization-recovery',120*2**20,operation='商品目录原冻结统计复算')
    result=module.measure(tmp,questions)
    def content(path):
        with gzip.open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    for name in ('held-predictions.jsonl.gz','catalog-evidence.jsonl.gz'):assert content(tmp/name)==content(w/name)
    assert file_sha(tmp/'case_results.jsonl')==file_sha(w/'case_results.jsonl')
    detail=dict(recovery='Original outputs reproduced byte-for-byte after decompression. Convert numpy.int64 to JSON integers at serialization only.',products=len(questions))
    save(w/'recovery.json',detail)
    reported=json.loads(json.dumps(result,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    report=dict(run=rid,state='completed',source=src,parent=parent,**reported);save(w/'conclusion.json',report)
    shutil.copyfile(ROOT/'tests/gpt5/abo_colour_material.py',w/'source-retrieval.py');shutil.copyfile(Path(__file__),w/'serialization-recovery.py')
    roles={'questions.jsonl.gz':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','test.py':'script','conclusion.json':'results','source.json':'reproducibility','history.json':'reproducibility','held-predictions.jsonl.gz':'evidence','catalog-evidence.jsonl.gz':'evidence','source-retrieval.py':'script','serialization-recovery.py':'script','recovery.json':'reproducibility'}
    save(w/'files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    ack=c.submit(rid,w/'files.json','completed',json.dumps(report,ensure_ascii=False))
    receipt=c.request('/runs/'+rid+'/receipt?verify=true');assert receipt['readback_verified'] and receipt['receipt_sha256']==ack['receipt_sha256']
    for a in receipt['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=160) as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==file_sha(w/a['name'])==a['sha256']
    assert tmp.resolve()==(w.resolve()/'serialization-recovery') and all(p.is_file() for p in tmp.iterdir())
    cleared=sum(f.stat().st_size for f in tmp.iterdir());shutil.rmtree(tmp)
    save(OUT/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],evidence=receipt['evidence_status'],artifacts=len(receipt['artifacts']),cleared=cleared))
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':close(sys.argv[1])
