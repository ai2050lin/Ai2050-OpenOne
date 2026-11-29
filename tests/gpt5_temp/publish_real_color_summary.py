"""Append the offline report and viewer to the completed final run; verify all six source receipts."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha

BASE=ROOT/'tests/gpt5/result/real_object_color_atlas_v1'
RUN=BASE.parent/'routine-work'
paths=[RUN/'run-8gjenu06',BASE/'object-photo-ee4eb14f9e484e1e0b6f50',RUN/'run-a14e8pwn',RUN/'run-7tfvu44i',RUN/'run-atdtix1h',RUN/'run-7qcv4s2e']
def read(p):return json.loads(p.read_bytes())


def main(client):
    checked_dir(BASE,32*2**20,operation='核验研究来源与归档研究回放')
    qa=read(BASE/'browser-check.json')
    assert qa['cases']==3758 and qa['actualUnits']==32 and qa['firstPoint']['z']==72.5 and not qa['errors']
    allruns=[]
    for directory in paths:
        local=read(directory/'server-receipt.json')
        rid=local['run_id'];plan=read(directory/'protocol.json')
        response=client.request('/runs/'+rid+'/receipt?verify=true')
        assert response['receipt_sha256']==local['receipt_sha256'] and response['readback_verified']
        method=plan['analysis']['method_version']
        matches=client.request('/runs?'+urlencode(dict(method=method,limit=50)))
        assert any(r['id']==rid for r in matches['items'])
        index={a['name']:a for a in response['artifacts']}
        for n in ('conclusion.json','case_results.jsonl','questions.jsonl'):
            assert file_sha(directory/n)==index[n]['sha256']
        # Fetch the actual bytes of every headline result, independent of the local copy.
        artifact=index['conclusion.json']
        with client.http.open(Request(client.base+'/api/test-archive/objects/'+artifact['sha256'],headers=client.auth),timeout=60) as src:
            assert src.read(artifact['size']+1)==(directory/'conclusion.json').read_bytes()
        allruns.append(dict(run=rid,method=method,receipt=response['receipt_sha256'],evidence=response['evidence_status'],
                            query_hits=matches['total'],result_sha=artifact['sha256']))
    work=paths[-1]
    names={'object-color-summary.md':BASE/'真实物体颜色研究总结.md','object-color-3d.html':BASE/'真实物体颜色-原生3D回放.html',
           'object-color-browser-check.json':BASE/'browser-check.json','object-color-view.py':ROOT/'tests/gpt5/real_object_color_view.py',
           'object-color-browser-test.cjs':ROOT/'tests/gpt5/test_real_object_color_view.cjs'}
    # Preserve the frozen experiment, the old manifest and every original artifact.
    old=read(work/'server-receipt.json')
    combined=read(work/'archive-files.json')
    if not all(n in {a['name'] for a in old['artifacts']} for n in names):
        save(work/'pre-summary-receipt.json',old)
        for name,src in names.items():
            shutil.copyfile(src,work/name)
            combined['files'].append(dict(path=name,role='derived' if not name.endswith(('.py','.cjs')) else 'script',retention='important'))
        save(work/'summary-archive-files.json',combined)
        old=client.submit(old['run_id'],work/'summary-archive-files.json','completed',
            json.dumps(read(work/'conclusion.json'),ensure_ascii=False),parent_manifest_sha=old['manifest_sha256'])
    assert old['readback_verified']
    for n,src in names.items():
        a=next(v for v in old['artifacts'] if v['name']==n)
        with client.http.open(Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth),timeout=90) as r:
            assert hashlib.sha256(r.read(a['size']+1)).hexdigest()==a['sha256']==file_sha(src)
    allruns[-1]['receipt']=old['receipt_sha256']
    save(BASE/'research-readback.json',dict(source_runs=allruns,final_receipt=old['receipt_sha256'],summary_run=old['run_id'],
        archived_bundle=list(names),browser_cases=qa['cases'],evidence=old['evidence_status'],verified=True))
    print(old['run_id'],old['receipt_sha256'],len(allruns),len(names),flush=True)


if __name__=='__main__':main(Client(token_file=Path(sys.argv[1])))
