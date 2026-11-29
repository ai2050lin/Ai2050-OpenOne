"""Record the relevant trusted-center searches and verify parent identities."""
from pathlib import Path
from urllib.parse import urlencode
import json,sys
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save

area=checked_dir(root/'tests/gpt5/result/entry_context_v1',2*2**30,operation='登记字段与颜色知识查重')
c=Client(token_file=sys.argv[1])
searches=[('method','qwen-entry-context-vocab.v1'),('method','photo-colour-native-coverage.v1'),
    ('family','matched-source-sequence'),('q','普通词'),('q','登记表'),('q','颜色词'),('q','同剂量'),('q','无提示'),('q','同色异序')]
hits=[]
for k,v in searches:
    r=c.request('/runs?'+urlencode({k:v,'limit':30}))
    hits.append(dict(key=k,value=v,total=r['total'],matches=[{j:x.get(j) for j in ('id','title','state','reason')} for x in r['items']]))
base=root/'tests/gpt5/result';previous=json.loads((base/'ordered_object_cues_v1/model/closeout.json').read_bytes())
parents={}
for name,w in [('calibration',root/previous['work']),('native',base/'routine-work/run-7tfvu44i'),('dose',base/'routine-work/run-bt3tadh4')]:
    ack=json.loads((w/'server-receipt.json').read_bytes())
    rr=c.request('/runs/'+ack['run_id']+'/receipt?verify=true')
    assert rr['readback_verified'] and not rr['missing_core_roles'] and rr['receipt_sha256']==ack['receipt_sha256']
    parents[name]=dict(run=rr['run_id'],receipt=rr['receipt_sha256'],work=w.relative_to(root).as_posix(),artifacts={v['name']:v['sha256'] for v in rr['artifacts']})
save(area/'history.json',dict(hits=hits,parents=parents,increment='Orthogonal contextual header and registered vocabulary with verbatim matched positions; inventory retained unprompted same-object native sources before proposing any new causal edge.'))
print([r['total'] for r in hits],flush=True)
