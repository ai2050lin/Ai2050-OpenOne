"""Look up this request contrast and verify the open parent materials by digest."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from fine_colour_history import D as FINE, Client, ROOT, read, save, checked_dir, file_sha

D=FINE.parent/'fine_colour_request_v1'
REQUEST=FINE.parent/'unaided_colour_shape_request_v1'
PILOT=FINE.parent/'unaided_request_discovery_pilot_v1'
JOIN=FINE.parent/'colour_identity_request_join_v1'
BASE=FINE.parent/'unaided_name_colour_memory_v1'
METHOD='object-fine-colour-versus-shape-request.v1'
TITLE='同一物名的细色词排序在颜色和形状请求间保留多少'
WHY='复用原属性请求、真实结束状态、独立细色词表和原生末层，核验单词替换前后相同物名的细色词偏好。与同基本色错名和仅凭基本色的解释比较，按原行为门分别记录能测到的请求和仍无证据的句式。'

def search(token):
    checked_dir(D,2*1024**3,operation=TITLE)
    cl=Client(token_file=token)
    queries=[]
    for field,term in [('method',METHOD)]+[('q',s) for s in ('细色词','相同物名','颜色或形状','同前缀','请求词','形状请求','非基本色')]:
        v=cl.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=v['total'],items=[(x['id'],x['plan']['title']) for x in v['items']]))
    parents={}
    for p,files in [(FINE,['protocol.json','items.jsonl','lexicon.json','case_results.jsonl','next-history.json','capture.json','wordnet-license.txt']),
                    (FINE.parent/'two_frame_typical_v1',['protocol.json','position-fields.npz']),
                    (BASE,['protocol.json','questions.jsonl','native-answers.jsonl','native.json','conclusion.json']),
                    (REQUEST,['protocol.json','questions.jsonl','case_results.jsonl','native-answers.jsonl','native.json','conclusion.json']),
                    (PILOT,['protocol.json','questions.jsonl','case_results.jsonl','native-answers.jsonl','native.json','conclusion.json']),
                    (JOIN,['protocol.json','conclusion.json']),
                    (FINE.parent/'unaided_colour_answer_audit_v1',['protocol.json','conclusion.json'])]:
        a=read(p/'closeout.json');work=ROOT/a['work']
        rec=cl.request('/runs/'+a['run']+'/receipt?verify=true')
        assert rec['readback_verified'] and not rec['missing_core_roles'] and rec['receipt_sha256']==a['receipt']
        hashes={o['name']:o['sha256'] for o in rec['artifacts']}
        if p in (BASE,REQUEST,PILOT):
            files=files+list(read(work/'native.json')['files'])
        if p==FINE:
            files=files+list(read(work/'capture.json')['files'])
        for n in set(files):assert file_sha(work/n)==hashes[n],(work,n)
        parents[p.name]=dict(run=a['run'],work=a['work'],receipt=a['receipt'],files={n:hashes[n] for n in sorted(set(files))})
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,previous=read(FINE/'next-history.json'),increment=WHY))
    print([(v['term'],v['total']) for v in queries],flush=True)
if __name__=='__main__':
    import sys
    search(sys.argv[1])
