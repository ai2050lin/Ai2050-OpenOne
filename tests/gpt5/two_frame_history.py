"""Check actual registered protocols and the hashes of open data before freezing a panel."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from colon_reference_conflict import D as PREVIOUS, TYP, Client, read, save, file_sha, checked_dir, ROOT
from neutral_colon_history import SURVEY, EXTRA

D=PREVIOUS.parent/'two_frame_typical_v1'
BASE=PREVIOUS.parent/'unaided_name_colour_memory_v1'
DUAL=PREVIOUS.parent/'unaided_dual_target_v1'
ALT=[ROOT/read(PREVIOUS.parent/n/'closeout.json')['work'] for n in
     ('unaided_bilingual_colour_pilot_v1','unaided_yellow_factorial_v1')]
METHOD='unaided-two-frame-typical-disagreement.v1'
TITLE='先按人类典型色选物名，两种英文自由回答是否持续报同一个不同色'
WHY='从已冻结的强人类典型色和可对齐物义出发，以同一物义两种无提示英文问法自然结束、明确报相同异色为主量。复用完全相同的原题与输出，只补缺失的问法。先前的单问冒号、双语读出和照片统计没有测定这一范围。'

def history(token):
    checked_dir(D,3*2**30,operation=TITLE)
    client=Client(token_file=token)
    queries=[]
    for field,term in [('method',METHOD)]+[('q',w) for w in ('人类典型色','两种问法','同一物名','无提示','模型实际选色')]:
        res=client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,query=term,total=res['total'],runs=[(x['id'],x['plan']['title']) for x in res['items']]))
    common=['protocol.json','questions.jsonl']
    parents={}
    for p,files in [(PREVIOUS,['next-history.json','conclusion.json']), (TYP,['materials.jsonl','material-seal.json','scope-review.json']),
            (DUAL,['protocol.json','conclusion.json']), (BASE, common+['native-answers.jsonl','native.json','conclusion.json']),
            *[(p,common+['native-answers.jsonl','native.json']) for p in ALT],
            *[(p,common) for p in (SURVEY,EXTRA)]]:
        old=read(p/'server-receipt.json'); rid=old['run_id']; rec=client.request('/runs/'+rid+'/receipt?verify=true')
        assert rec['readback_verified'] and not rec['missing_core_roles'] and rec['receipt_sha256']==old['receipt_sha256']
        hashes={a['name']:a['sha256'] for a in rec['artifacts']}
        if p==BASE:files=files+list(read(p/'native.json')['files'])
        for n in files: assert file_sha(p/n)==hashes[n],(str(p),n)
        parents[p.name]=dict(run=rid,receipt=rec['receipt_sha256'],files={n:hashes[n] for n in files})
    save(D/'history.json',dict(queries=queries,utc=datetime.now(timezone.utc).isoformat(),parents=parents,reason=WHY,
         previous=read(PREVIOUS/'next-history.json')))
    print([(v['query'],v['total']) for v in queries],len(parents),'verified',flush=True)
if __name__=='__main__':
    import sys
    history(sys.argv[1])
