"""Bind the completed mixture and the open source registries before any new-family selection."""
from datetime import datetime,timezone
from urllib.parse import urlencode
from full_request_mixture_material import D as CALIBRATED, TRANSFER, TRAIN, Client, read, save, file_sha, checked_dir

D=CALIBRATED.parent/'frozen_request_new_family_v1'
METHOD='frozen-request-mixture-new-families.v1'

def history(token):
    checked_dir(D,2**30,operation='新物名家族的来源回执与冻结预测器核对')
    client=Client(token_file=token)
    hits=[]
    for field,term in [('method',METHOD),('q','新物名家族'),('q','问色首词'),('q','概率混合'),('q','全词表预测')]:
        v=client.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(term=term,field=field,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    assert not hits[0]['total']
    old=read(CALIBRATED/'next-history.json')
    expected=old['parents']|{CALIBRATED.name:dict(run=read(CALIBRATED/'registration.json')['id'],receipt=read(CALIBRATED/'closeout.json')['receipt'],
         files={n:file_sha(CALIBRATED/n) for n in ('weight.json','seal.json','conclusion.json','protocol.json','next-history.json')})}
    confirmed={}
    for name,parent in expected.items():
        folder=CALIBRATED.parent/name;v=client.request('/runs/'+parent['run']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==parent['receipt']
        hs={a['name']:a['sha256'] for a in v['artifacts']}
        assert all(h==hs[n]==file_sha(folder/n) for n,h in parent['files'].items())
        confirmed[name]=parent
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=hits,parents=confirmed,
        increment='固定3266的53个发现家族、3268全词表偏移与共同分布、3269唯一混合权重。先在已有实名调查中按家族和已测题去重，查找能独立于这95个物名的受试家族。只核对可用材料，保持英文问题与原两臂不变。此前研究的24对真实异色身份门另计。'))
    save(D/'upstream-seal.json',dict(history=file_sha(D/'history.json'),coefficient=read(CALIBRATED/'weight.json')['value'],
        coefficient_sha=file_sha(CALIBRATED/'weight.json'),parameter_sha=file_sha(TRANSFER/'fit.npz'),training=53,exposed_evaluation=42,
        scope='No proposed object names, external rows, family capacity or new model answers have been read or scored in this setup. Check actual eligible identity support before acquisition.'))
    print('Verified five parent receipts and predictor identity before selecting new subjects.',flush=True)
if __name__=='__main__':
    import sys
    history(sys.argv[1])
