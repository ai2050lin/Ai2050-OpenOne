"""Verify open data identities and record the incremental early-prediction question."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from complete_spelling_history import D as TARGET,REQUEST,ROOT,Client,read,save,file_sha,checked_dir

D=TARGET.parent/'early_fine_colour_v1'
NATIVE=D.parent/'unaided_colour_shape_request_v1'
BASE=D.parent/'unaided_name_colour_memory_v1'
METHOD='fine-colour-early-state-forecast.v1'
TITLE='提问前的物名状态能否超过词形和静态嵌入预报十四个细色词'
WHY='以真实两步条件词概率为目标，固定 B20 物名末位置，在历史家族划分上比较同维静态嵌入、拼写、类别及联合基线对未来完整细色词向量的预测，分别复核问色与形状。'

def search(token):
    checked_dir(D,1*2**30,operation=TITLE);client=Client(token_file=token)
    terms=[('method',METHOD)]+[('q',w) for w in ('细色词','提问前','物名状态','物名末','静态嵌入','早期预测','十四词')]
    qs=[]
    for f,w in terms:
        a=client.request('/runs?'+urlencode({f:w,'limit':100}));qs.append(dict(field=f,term=w,total=a['total'],ids=[(v['id'],v['plan']['title']) for v in a['items']]))
    prev=read(TARGET/'next-history.json');parents={}
    needed=[(TARGET,['protocol.json','questions.jsonl','case_results.jsonl','material.json','conclusion.json','next-history.json']),
            (REQUEST,['material.json','matches.json','panel.jsonl','reference.jsonl','protocol.json']),
            (NATIVE,['questions.jsonl','native.json','protocol.json',*read(NATIVE/'native.json')['files']]),
            (BASE,['questions.jsonl','native.json','protocol.json'])]
    for folder,names in needed:
        a=read(folder/'closeout.json');rid=a.get('run') or read(folder/'server-receipt.json')['run_id']
        b=client.request('/runs/'+rid+'/receipt?verify=true');assert b['readback_verified'] and not b['missing_core_roles'] and b['receipt_sha256']==read(folder/'server-receipt.json')['receipt_sha256']
        hashes={x['name']:x['sha256'] for x in b['artifacts']}
        for k in names:assert file_sha(folder/k)==hashes[k],(folder.name,k)
        parents[folder.name]=dict(run=rid,receipt=b['receipt_sha256'],files={k:hashes[k] for k in names})
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=qs,parents=parents,previous=prev,increment=WHY))
    print([(q['term'],q['total']) for q in qs],flush=True)
if __name__=='__main__':
    import sys
    search(sys.argv[1])
