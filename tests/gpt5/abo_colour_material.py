"""Source retrieval before the preregistered listing-level comparison."""
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

OUT=ROOT/'tests/gpt5/result/abo_type_colour_v1'
URL='https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-listings.tar'
PARENT=ROOT/'tests/gpt5/result/routine-work/run-8gjenu06'
METHOD='abo-type-to-listed-colour.v1'

def prepare(token):
    checked_dir(OUT,512*2**20,operation='ABO 商品元数据与公开来源核对')
    c=Client(token_file=token); checks=[]
    for key,term in [('method',METHOD),('q','ABO'),('q','商品颜色'),('method','real-object-color-photo-holdout.v1')]:
        response=c.request('/runs?'+urlencode({key:term,'limit':30}))
        checks.append(dict(query={key:term},total=response['total'],matches=[r['id'] for r in response['items']]))
    if checks[0]['total']:raise ValueError('Already registered: inspect and reuse the matching official record.')
    parent=json.loads((PARENT/'server-receipt.json').read_bytes())['run_id']
    receipt=c.request('/runs/'+parent+'/receipt?verify=true')
    assert receipt['readback_verified']
    for name in ('case_results.jsonl','questions.jsonl','protocol.json'):
        assert file_sha(PARENT/name)==next(a['sha256'] for a in receipt['artifacts'] if a['name']==name)
    save(OUT/'history.json',dict(checks=checks,parent=parent,receipt=receipt['receipt_sha256']))
    target=OUT/'abo-listings.tar'
    if not target.exists():
        with urlopen(URL,timeout=120) as src,target.with_suffix('.part').open('wb') as f:
            chunks=0
            while data:=src.read(1024**2):
                chunks+=1;f.write(data)
                if chunks%16==0:print('Downloaded',chunks,'MiB',flush=True)
            assert f.tell()==int(src.headers['Content-Length'])
        target.with_suffix('.part').replace(target)
    save(OUT/'source.json',dict(url=URL,sha256=file_sha(target),size=target.stat().st_size,
       credit='Amazon.com; ABO dataset: Collins et al., CVPR 2022 and the ABO team',license='https://creativecommons.org/licenses/by/4.0/',
       documentation='https://amazon-berkeley-objects.s3.amazonaws.com/index.html'))
    print('Source and prior checked',target.stat().st_size,flush=True)

if __name__=='__main__':prepare(sys.argv[1])
