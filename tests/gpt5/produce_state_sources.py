"""Register source reuse for a paired fruit-surface colour study."""
from pathlib import Path
import sys
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
import json

OUT=ROOT/'tests/gpt5/result/produce_state_colour_v1'
METHOD='produce-surface-ripeness-native.v1'

def preflight(token):
    checked_dir(OUT,2*2**30,operation='果皮成熟状态查重及材料核查')
    c=Client(token_file=token)
    searches=[]
    for field,term in [('method',METHOD),('q','ripeness'),('q','maturity'),('q','unripe'),('q','ripening'),('q','成熟度'),('q','成熟前后'),('q','果皮'),('q','同一物体'),('q','档案赋色'),('q','真实植物'),('q','物体颜色')]:
        r=c.request('/runs?'+urlencode({field:term,'limit':30}))
        searches.append(dict(field=field,term=term,total=r['total'],items=[dict(id=y['id'],title=y.get('title')) for y in r['items']]))
    parents={}
    for work in ['run-5pdupgy3','run-30n_y8il','run-7tfvu44i','run-0iu68ny8']:
        w=ROOT/'tests/gpt5/result/routine-work'/work
        old=json.loads((w/'server-receipt.json').read_bytes())
        ack=c.request('/runs/'+old['run_id']+'/receipt?verify=true')
        assert ack['readback_verified']
        for name in ('questions.jsonl','case_results.jsonl','conclusion.json'):
            assert file_sha(w/name)==next(a['sha256'] for a in ack['artifacts'] if a['name']==name)
        parents[work]=dict(run=old['run_id'],receipt=ack['receipt_sha256'])
    assert searches[0]['total']==0
    save(OUT/'history.json',dict(queries=searches,parents=parents,local_related=['phase576_natural_fruit_protocol.py','phase1083_same_carrier_attribute_protocol.py'],adds='Same named produce and same intact surface at two documented developmental stages, including unchanged-colour cultivars; unrestricted answer, state-only and object-only baselines, positional traces.'))
    print([(q['term'],q['total']) for q in searches],flush=True)

if __name__=='__main__':preflight(sys.argv[1])
