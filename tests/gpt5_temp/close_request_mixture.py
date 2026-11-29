"""Verify the record, all retrieved objects and the same-case archive index."""
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, finish, publish
from full_request_mixture_material import D, TRAIN, TRANSFER, TITLE, Client, read, save, file_sha
from request_mixture_study import WHY

def next_stage(token):
    c=Client(token_file=token);search=[]
    for field,term in [('method','frozen-request-mixture-new-families.v1'),('q','概率混合'),('q','问色分布'),
                       ('q','新物名家族'),('q','典型色调查'),('q','问色首词')]:
        x=c.request('/runs?'+urlencode({field:term,'limit':100}))
        search.append(dict(field=field,term=term,total=x['total'],items=[(r['id'],r['plan']['title']) for r in x['items']]))
    ref=D.parent/'typical_photo_conflict_v1';original=D.parent/'unaided_name_colour_memory_v1'
    parents={}
    for folder,needed in [(ref,['materials.jsonl','protocol.json']),(original,['questions.jsonl','protocol.json']),
                          (TRAIN,['questions.jsonl','vocab.json']),(TRANSFER,['material.json','questions.jsonl','fit.npz','protocol.json'])]:
        rec=read(folder/'server-receipt.json');v=c.request('/runs/'+rec['run_id']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==rec['receipt_sha256']
        hashes={x['name']:x['sha256'] for x in v['artifacts']}
        assert all(hashes[n]==file_sha(folder/n) for n in needed)
        parents[folder.name]=dict(run=v['run_id'],receipt=v['receipt_sha256'],files={n:hashes[n] for n in needed})
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=search,parents=parents,
         increment='已有暴露家族诊断通过三项相对门。固定原53个家族的共同分布与统一偏移、固定本轮lambda，在没有参加3266/3268的物名与词义家族上进行首次前瞻复制。保持句式和配对规则，先对具体身份及旧材料覆盖进行容量核对。'))
    print([(x['term'],x['total']) for x in search],flush=True)

def archive(token):
    v=read(D/'validation.json');b=read(D/'browser.json')
    assert v['rows']==b['rows']==88 and v['native_values']==88*151936 and v['forecasts']==42*151936 and v['kl_scores']==168
    assert v['lambda_error']<2e-6 and v['max_error']<1e-9 and len(b['checked'])==4 and b['empty'] and not b['errors']
    roles=common_roles()
    for n in ('source.json','material-preview.json','seal.json','weight.json','folds.jsonl','forecast-seal.json','scores.json','paired-results.jsonl','object-summary.json','forecast.npz'):
        roles[n]='evidence'
    roles['native-checkpoints.json']='native_field'
    roles['next-history.json']='reproducibility'
    shutil.copyfile(__file__,D/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    scripts=('request_mixture_study.py request_mixture_score.py request_mixture_review.py request_mixture_report.py full_request_mixture_material.py full_request_shift_score.py '
             'full_request_shift.py full_request_shift_view.html test_full_request_shift.cjs lexicon_specificity_material.py lexicon_specificity_history.py '
             'neutral_request_material.py neutral_lexicon_transfer_material.py unaided_colour_memory.py b29_cache_review.py build_object_colour_index.py').split()
    publish(D,WHY,roles,scripts,token)

def memo():
    from build_object_colour_index import lookup
    names=defaultdict(set)
    for q in read(D/'lookup.json'):names[q['name']].add(q['id'])
    for name,ids in names.items():
        with redirect_stdout(StringIO()) as out:lookup(name)
        rows=[json.loads(s) for s in out.getvalue().splitlines() if TITLE in s]
        assert {r['case'] for r in rows if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==ids
    finish(D,D,3269,TITLE,PAGE)
    print('Verified',len(names),'names and',sum(map(len,names.values())),'case URLs.',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='memo':memo()
    else:{'next':next_stage,'archive':archive}[sys.argv[1]](sys.argv[2])
