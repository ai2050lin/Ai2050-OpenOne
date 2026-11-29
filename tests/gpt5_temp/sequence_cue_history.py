"""Search the trusted center for ordered real-object and read-direction controls."""
from pathlib import Path
from urllib.parse import urlencode
import json
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save

area=checked_dir(root/'tests/gpt5/result/ordered_object_cues_v1',2*2**30,operation='条带线索与方向指令查重')
c=Client(token_file=sys.argv[1])
keys=[('method','real-stripe-donor-capacity.v1'),('method','qwen-stripe-explicit-order.v1'),
    ('family','band-order-position'),('q','同色异序'),('q','列色'),('q','条带'),('q','明示顺序'),
    ('q','反向'),('q','位置索引'),('q','电阻色环'),('q','部位')]
matches=[]
for k,v in keys:
    a=c.request('/runs?'+urlencode({k:v,'limit':30}))
    matches.append(dict(key=k,value=v,total=a['total'],records=[{s:r.get(s) for s in ('id','title','state','reason')} for r in a['items']]))
parent={}
for group,f in [('world','closeout.json'),('model','model/closeout.json')]:
    ack=json.loads((root/'tests/gpt5/result/flag_band_order_v1'/f).read_bytes())
    r=c.request('/runs/'+ack['run']+'/receipt?verify=true')
    assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==ack['receipt']
    parent[group]=dict(id=ack['run'],receipt=r['receipt_sha256'],artifacts={x['name']:x['sha256'] for x in r['artifacts']})
save(area/'history.json',dict(matches=matches,parent=parent,increment='Reuse opened unprompted behavior. Count actual differently ordered, same-palette donors; compare labelled true or misbound cards and matched ordinary noncolor sequences on the same read direction. Keep the original reserve sealed.'))
print([(m['key'],m['total']) for m in matches],flush=True)
