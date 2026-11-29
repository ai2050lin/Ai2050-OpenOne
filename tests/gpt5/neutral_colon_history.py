"""Search the authenticated research archive and verify only the exposed parent files."""
from datetime import datetime,timezone
from urllib.parse import urlencode
from pathlib import Path
import sys
from b29_colour_cache import ROOT,R,Client,read,save,checked_dir,file_sha
D=R/'neutral_colon_second_v1'
METHOD='unaided-neutral-first-object-second-color.v1'
TITLE='同一自然冒号之后，物名能否预报模型第二步的颜色'
WHY='复用 1421 名旧调查和两步原值，固定首冒号并隔离语义家族，用另一问法的同身份第一步信息盲报第二步，同时与同大类、匹配词形长度、只看句式的基线比较。'
SURVEY=R/'routine-work/run-8gjenu06'
EXTRA=R/'routine-work/run-atdtix1h'
CACHE=R/'b29_within_layout_v1'
CONT=R/'b39_colour_continuation_v1'
def search(token):
    checked_dir(D,1200*2**20,operation=TITLE)
    c=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD)]+[('q',s) for s in ('冒号','第二步','自然标点','第二词','典型色与照片色','无提示物名','同类错名')]:
        result=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=result['total'],items=[(x['id'],x['plan']['title']) for x in result['items']]))
    old={}
    for key,p,names in [('survey',SURVEY,('protocol.json','questions.jsonl','case_results.jsonl')),
             ('extra',EXTRA,('protocol.json','questions.jsonl','case_results.jsonl')),
             ('cache',CACHE,('protocol.json','questions.jsonl','case_results.jsonl','capture.json','next-history.json',*read(CACHE/'capture.json')['files'])),
             ('answers',CONT,('questions.jsonl','branches.jsonl','case_results.jsonl'))]:
        rc=read(p/'server-receipt.json');rid=rc.get('run_id') or rc.get('run') or read(p/'closeout.json')['run']
        proof=c.request('/runs/'+rid+'/receipt?verify=true')
        assert proof['readback_verified'] and rc['receipt_sha256']==proof['receipt_sha256']
        hashes={x['name']:x['sha256'] for x in proof['artifacts']}
        assert all(file_sha(p/n)==hashes[n] for n in names)
        old[key]=dict(run=rid,receipt=proof['receipt_sha256'],files=hashes)
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=old,increment=WHY,prior=read(CACHE/'next-history.json')))
    print([(v['term'],v['total']) for v in queries],flush=True)
if __name__=='__main__':search(sys.argv[1])
