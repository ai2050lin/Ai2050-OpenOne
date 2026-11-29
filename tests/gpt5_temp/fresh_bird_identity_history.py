from pathlib import Path
from urllib.parse import urlencode
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
import json
read=lambda p:json.loads(p.read_bytes())
d=checked_dir(root/'tests/gpt5/result/fresh_bird_identity_v1',600*2**20,operation='新鸟名同部位异色容量与正式查重')
c=Client(token_file=sys.argv[1])
lookups=[('method','cub-fresh-name-fixed-part.v1'),('method','qwen-fresh-bird-part-identity.v1'),('q','鸟'),('q','喙'),('q','足色'),('q','翼色'),('q','羽区'),('q','同一上位'),('q','物名'),('q','随机单元')]
hits=[]
for key,value in lookups:
    r=c.request('/runs?'+urlencode({key:value,'limit':50}))
    hits.append(dict(key=key,term=value,total=r['total'],items=[{k:i.get(k) for k in ('id','title','state','reason')} for i in r['items']]))
d0=d.parent;parents={}
for name,rid,p in [('bird',read(d0/'bird_part_material_v1/closeout.json')['run'],d0/'bird_part_material_v1'),('words',read(d0/'routine-work/run-8gjenu06/server-receipt.json')['run_id'],d0/'routine-work/run-8gjenu06'),('extra',read(d0/'routine-work/run-atdtix1h/server-receipt.json')['run_id'],d0/'routine-work/run-atdtix1h'),('neural',read(d0/'photo_colour_random_readout_v1/closeout.json')['run'],d0/'photo_colour_random_readout_v1')]:
    ack=c.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    parents[name]=dict(run=rid,receipt=ack['receipt_sha256'],work=p.relative_to(root).as_posix(),files={f['name']:f['sha256'] for f in ack['artifacts']})
save(d/'history.json',dict(hits=hits,parents=parents,increment='Fixed anatomical feature outside seven previously scored plumage parts: identify genuinely unqueried, non-colour-named same-genus siblings with different colours in two original photo splits and unrelated species of the same colour. No old Qwen answers used to choose outcomes.'))
print([(h['term'],h['total']) for h in hits],flush=True)
