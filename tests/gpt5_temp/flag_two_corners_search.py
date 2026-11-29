"""Look up previous registered material before assembling a paired-part study."""
from pathlib import Path
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
import json

base = ROOT / 'tests/gpt5/result/flag_corner_identity_v1'
out = checked_dir(base / 'diagonal-parts', 3 * 2**30, operation='双旗角查重与实验预算')
method = 'qwen14-dual-flag-opposite-corner.v1'
client = Client(token_file=sys.argv[1]); hits = []
for key, value in [('method',method),('family','flag-corner-identity'),('q','旗角'),('q','左上角'),('q','右下角'),('q','同属'),('q','成熟状态'),('q','资料'),('q','CIELAB')]:
    response = client.request('/runs?' + urlencode({key:value,'limit':15}))
    hits.append(dict(query=[key,value],total=response['total'],runs=[r['id'] for r in response['items']]))
receipts = {}
for key in ('material','behavior'):
    ack = json.loads((base / ('closeout-'+key+'.json')).read_bytes())
    receipt = client.request('/runs/'+ack['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and not receipt['missing_core_roles'] and receipt['receipt_sha256'] == ack['receipt']
    receipts[key] = dict(run=ack['run'],receipt=ack['receipt'],files={i['name']:i['sha256'] for i in receipt['artifacts']})
save(out/'historical-search.json',dict(hits=hits,parents=receipts,increment='Same real item, change a named part. Reuse already measured original upper answers and natural fields; add only the unmeasured opposite corner or genuinely unopened validation prompts.'))
print([(x['query'][0],x['total']) for x in hits]);assert hits[0]['total']==0
