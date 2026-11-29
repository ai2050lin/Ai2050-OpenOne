"""Verify receipts and the two nonoverlapping family lists for the calibration follow-up."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from full_request_shift import D as TRANSFER, TRAIN, Client, checked_dir, read, save, file_sha, lines

D=TRANSFER.parent/'full_request_prior_mixture_v1'
METHOD='object-request-prior-mixture-calibration.v1'
TITLE='训练家族选定的一个概率混合比例能否同时胜过物名预测与共同问色分布'

def prepare(token):
    checked_dir(D,2**30,operation=TITLE)
    c=Client(token_file=token);search=[]
    for field,term in [('method',METHOD),('q','请求偏移'),('q','概率混合'),('q','全词表校准'),('q','共同问色')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        search.append(dict(field=field,term=term,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    parents={}
    for folder,required in [(TRAIN,['questions.jsonl','vocab.json','protocol.json']),
                            (TRANSFER,['questions.jsonl','material.json','fit-seal.json','forecast-seal.json','next-history.json','conclusion.json','protocol.json'])]:
        loc=read(folder/'server-receipt.json')
        rec=c.request('/runs/'+loc['run_id']+'/receipt?verify=true')
        assert loc['receipt_sha256']==rec['receipt_sha256'] and rec['readback_verified'] and not rec['missing_core_roles']
        hs={a['name']:a['sha256'] for a in rec['artifacts']}
        assert all(file_sha(folder/n)==hs[n] for n in required)
        parents[folder.name]=dict(run=rec['run_id'],receipt=rec['receipt_sha256'],files={n:hs[n] for n in required})
    existing=read(TRANSFER/'next-history.json')
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=search,parents=parents,prior_terms=[q['term'] for q in existing['queries']],
        increment='已有单一偏移在同物比错名准确，却未胜共同分布。研究新增一个仅用53个训练家族逐个留一家族校准的概率混合权重；目标是评价历史42物名上的过度集中解释、相对两个端点和错名的额外增益。'))
    assert not search[0]['total']
    source=lines(TRAIN/'questions.jsonl');rep=lines(TRANSFER/'questions.jsonl')
    fit={a:{q['family_id']:q['case_id'] for q in source if q['condition']==a} for a in ('word','color')}
    held={a:{q['family_id']:q['case_id'] for q in rep if not q['anchor'] and q['arm']==a} for a in ('word','color')}
    assert len(fit['word'])==53 and set(fit['word'])==set(fit['color'])
    assert len(held['word'])==42 and set(held['word'])==set(held['color']) and not fit['word'].keys()&held['word'].keys()
    m=read(TRANSFER/'material.json')
    assert len(m['pairs'])==21 and len(set(sum(m['pairs'],[])))==42
    save(D/'material-preview.json',dict(history=file_sha(D/'history.json'),parent_run=parents[TRANSFER.name]['run'],
         train=len(fit['word']),held=len(held['word']),pairs=len(m['pairs']),arm_cases=dict(fit=fit,held=held),
         exposure='Historical held families now also exposed for previous whole-vocabulary experiment; not independent replication of calibration.',
         new_outcomes_read=False,new_model_forwards=0,gate='Both historical task behaviour and snapshot anchors must be inherited. No relaxation of the 24 independent external identity-pair criterion.'))
    print('Receipt and disjoint-family inventory verified:',len(fit['word']),len(held['word']),len(m['pairs']),flush=True)

if __name__=='__main__':
    import sys
    prepare(sys.argv[1])
