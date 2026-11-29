"""Official archive discovery and immutable parent checks for real past-trial retrieval."""
import json
from pathlib import Path
import sys
from urllib.parse import urlencode

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

OUT=ROOT/'tests/gpt5/result/fruit_history_retrieval_v1'
WORK=OUT.parent/'routine-work'
PARENT=WORK/'run-m6fkboow'
METHOD='real-cultivar-prior-trial-retrieval.v1'
FEAS='real-cultivar-matched-history-coverage.v1'

def read(path):
    return json.loads(path.read_bytes())

def history(token):
    checked_dir(OUT,2*2**30,operation='查询真实实物历史匹配和预测的已有结果')
    c=Client(token_file=token)
    queries=[]
    for field,term in [('method',FEAS),('method',METHOD),('q','品种往年'),('q','跨年'),('q','成熟果色'),('q','品种果皮'),('q','同属'),('q','档案选源'),('q','绑定'),('q','trial history')]:
        q=c.request('/runs?'+urlencode({field:term,'limit':30}))
        queries.append(dict(term=term,total=q['total'],runs=[(r['id'],r.get('title')) for r in q['items']]))
    parents={}
    for w in (PARENT,WORK/'run-rjk0d4o4',WORK/'run-5pdupgy3',WORK/'run-0iu68ny8'):
        r=read(w/'server-receipt.json')
        ack=c.request('/runs/'+r['run_id']+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        objects={a['name']:a['sha256'] for a in ack['artifacts']}
        for n in ('questions.jsonl','case_results.jsonl','conclusion.json'):
            assert objects[n]==file_sha(w/n)
        parents[w.name]=dict(run=r['run_id'],receipt=ack['receipt_sha256'],objects={n:objects[n] for n in ('questions.jsonl','case_results.jsonl','conclusion.json')})
    save(OUT/'history.json',dict(queries=queries,parents=parents,
        adds='Use two different real plant accessions matched on crop and early fruit colour, and strictly earlier real records. Separate selecting an identity from predicting its later trial. Preserve future mismatches.'))
    print([(r['term'],r['total']) for r in queries])
    if any(r['total'] for r in queries[:2]):raise SystemExit('Exact methods already exist; read prior receipt before another acquisition.')

if __name__=='__main__':history(sys.argv[1])
