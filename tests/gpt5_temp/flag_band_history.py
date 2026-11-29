"""Record the archive search and parent receipts before opening new inputs."""
import json,sys
from pathlib import Path
from urllib.parse import urlencode
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest

d=checked_dir(root/'tests/gpt5/result/flag_band_order_v1',3*2**30,operation='条带顺序研究查重与预算')
c=Client(token_file=sys.argv[2]); read=lambda p:json.loads(p.read_bytes())
if sys.argv[1]=='search':
    hits=[]
    for k,v in [('method','flag-band-text-pixel.v1'),('method','qwen14-flag-bands-order-index.v1'),('family','flag-corner-identity'),('q','条带'),('q','条纹'),('q','部位'),('q','列表'),('q','顺序'),('q','开放式生成')]:
        r=c.request('/runs?'+urlencode({k:v,'limit':25}));hits.append(dict(key=k,value=v,total=r['total'],ids=[i['id'] for i in r['items']]))
    parents={}
    for key,n in [('material','reference-closeout.json'),('model','model/closeout.json')]:
        ack=read(root/'tests/gpt5/result/flag_corner_identity_v1/diagonal-parts'/n);a=c.request('/runs/'+ack['run']+'/receipt?verify=true');assert a['readback_verified'] and not a['missing_core_roles'] and a['receipt_sha256']==ack['receipt']
        parents[key]=dict(run=ack['run'],receipt=ack['receipt'],files={t['name']:t['sha256'] for t in a['artifacts']})
    save(d/'history.json',dict(hits=hits,parents=parents,increment='Test the colour inventory, complete ordered sequence in two directions, and the separate output for each stripe index on the same named items. The previous geometry sampled only corners.'))
    print([x['total'] for x in hits]);assert hits[0]['total']==hits[1]['total']==0
elif sys.argv[1]=='register':
    p=read(d/'protocol.json');f=c.preflight(p);save(d/'preflight.json',f)
    a=c.start(f,'flag-band-source-'+digest(p)[:19],'new_acquisition','首次对原版图册每个条带的有向文字和横纵扫描的所有原像素做配准，计算各图案的独立容量。')
    save(d/'registration.json',a);print(a['id'])
