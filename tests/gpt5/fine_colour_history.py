"""Check registered research and the precise source material used by the fine-colour readout."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from two_frame_history import D as PARENT,BASE as OLD,Client,ROOT,read,save,file_sha,checked_dir
D=PARENT.parent/'fine_colour_transfer_v1'
METHOD='object-fine-colour-within-basic-cross-frame.v1'
TITLE='同一典型色的物品，细色词的相对分数能否跨问法预测'
WHY='在同一人类基本色和独立家族中，以另一问法的同物分数预测未读取目标问法的细色词向量。与同典型色近类错名、逐词频率和只看11个基本色的预测比较，并另测扣除全体细色词共同升降后的预测。'
def search(token):
    checked_dir(D,1024**3,operation=TITLE)
    client=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD)]+[('q',s) for s in ('细分色词','同一典型色','同物名','细色词','不同物体','两种英文自由回答','全词表分布')]:
        r=client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    parents={}
    for p,files in [(PARENT,['protocol.json','questions.jsonl','panel.jsonl','items.jsonl','position-fields.npz','case_results.jsonl','next-history.json','validation.json','material-seal.json','wordnet-license.txt']),
                    (OLD,['protocol.json','native.json']), (PARENT.parent/'colour_net_token_v1',['protocol.json','conclusion.json']),
                    (PARENT.parent/'neutral_colon_second_v1',['protocol.json','conclusion.json'])]:
        ack=read(p/'closeout.json');r=client.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==ack['receipt']
        hs={v['name']:v['sha256'] for v in r['artifacts']}
        for n in files:assert file_sha(p/n)==hs[n]
        parents[p.name]=dict(run=ack['run'],receipt=ack['receipt'],hashes={n:hs[n] for n in files})
    save(D/'history.json',dict(checked=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,increment=WHY,previous=read(PARENT/'next-history.json')))
    print([(q['term'],q['total']) for q in queries],flush=True)
if __name__=='__main__':
    import sys
    search(sys.argv[1])
