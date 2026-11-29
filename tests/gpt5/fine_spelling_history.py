"""Check the research archive for equivalent analyses and bind the open parent inputs."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from fine_request_history import D as REQUEST,FINE,ROOT,Client,read,save,checked_dir,file_sha

D=REQUEST.parent/'fine_colour_spelling_v1'
METHOD='fine-colour-request-spelling-transfer.v1'
TITLE='同一物名的细色词偏好能否从小写迁移到首字母大写'
WHY='在既有两问法和颜色/形状请求中，冻结原细色词的四种拼写与实际分词交集，量化同物优势及问色额外增益跨大小写的保留程度，比较同拼写、同色异名和打乱词序。'

def search(token):
    checked_dir(D,2*1024**3,operation=TITLE)
    c=Client(token_file=token);queries=[]
    for field,s in [('method',METHOD)]+[('q',s) for s in ('细色词','大小写','前导空格','词形','拼写迁移','形状请求')]:
        q=c.request('/runs?'+urlencode({field:s,'limit':100}))
        queries.append(dict(field=field,term=s,total=q['total'],items=[(r['id'],r['plan']['title']) for r in q['items']]))
    prev=read(REQUEST/'next-history.json');parents={}
    for folder,files in [(REQUEST,['questions.jsonl','protocol.json','readouts.jsonl','answer-states.npz','material.json','matches.json','conclusion.json','forecast-seal.json','capture.json','next-history.json','lexicon.json']),
                         (FINE,['protocol.json','case_results.jsonl','items.jsonl','matches.json','lexicon.json','conclusion.json','capture.json','wordnet-license.txt'])]:
        ack=read(folder/'closeout.json')
        v=c.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==ack['receipt']
        hs={a['name']:a['sha256'] for a in v['artifacts']}
        if folder==FINE:files=files+list(read(FINE/'capture.json')['files'])
        for n in files:assert file_sha(folder/n)==hs[n],(folder,n)
        parents[folder.name]=dict(run=ack['run'],receipt=ack['receipt'],files={n:hs[n] for n in files})
    for key,p in prev['parents'].items():
        v=c.request('/runs/'+p['run']+'/receipt?verify=true');assert v['readback_verified'] and v['receipt_sha256']==p['receipt']
    save(D/'history.json',dict(queries=queries,parents=parents,utc=datetime.now(timezone.utc).isoformat(),previous=prev,increment=WHY))
    print([(r['term'],r['total']) for r in queries],flush=True)
if __name__=='__main__':
    import sys
    search(sys.argv[1])
