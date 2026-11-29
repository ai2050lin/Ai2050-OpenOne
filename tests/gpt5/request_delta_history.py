"""Identify open runs and validate source objects before starting the paired analysis."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from early_fine_history import D as EARLY, TARGET, NATIVE, REQUEST, ROOT, Client, read, save, file_sha, checked_dir

D=EARLY.parent/'request_fine_delta_v1'
METHOD='request-pair-fine-score-delta.v1'
TITLE='同物改问属性后，B20 的配对变化能否预报十四个细色词的变化'
WHY='固定同一物名、提示末位和位置，预报问色减问形状的完整细色词轮廓差；与统一请求偏移、提问前状态、单臂答前状态和同类同位置错配比较。'

def search(token):
    checked_dir(D,2**30,operation=TITLE)
    c=Client(token_file=token); hits=[]
    for f,w in [('method',METHOD)]+[('q',w) for w in ('请求差','物对特异','颜色和形状','属性请求','细色词','同位配对','提问前')]:
        page=c.request('/runs?'+urlencode({f:w,'limit':100}))
        hits.append(dict(field=f,term=w,total=page['total'],ids=[(x['id'],x['plan']['title']) for x in page['items']]))
    parents={}
    sources=[(EARLY,['material.json','early-fields.npz','capture.json','protocol.json','next-history.json','conclusion.json']),
             (TARGET,['case_results.jsonl','questions.jsonl','material.json','protocol.json','conclusion.json']),
             (NATIVE,['questions.jsonl','native.json','protocol.json',*read(NATIVE/'native.json')['files']]),(REQUEST,['matches.json','material.json'])]
    for folder,names in sources:
        old=read(folder/'server-receipt.json');rid=old['run_id'];r=c.request('/runs/'+rid+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==old['receipt_sha256']
        hs={a['name']:a['sha256'] for a in r['artifacts']}
        for n in names:assert file_sha(folder/n)==hs[n],(folder,n)
        parents[folder.name]=dict(run=rid,receipt=r['receipt_sha256'],files={n:hs[n] for n in names})
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=hits,parents=parents,increment=WHY,prior=read(EARLY/'next-history.json')))
    print([(q['term'],q['total']) for q in hits],flush=True)
if __name__=='__main__':
    import sys
    search(sys.argv[1])
