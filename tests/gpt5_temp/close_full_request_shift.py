"""Publish the two staged acquisitions and verify question-level retrieval by noun."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, finish, publish
from full_request_shift import D, TRAIN, PARENT, Client, read, save, file_sha, TITLE, WHY, DEPS


def next_history(token):
    c=Client(token_file=token)
    queries=[]
    method='object-request-prior-mixture-calibration.v1'
    for field,term in [('method',method),('q','请求偏移'),('q','问色分布'),('q','概率混合'),('q','全词表校准'),('q','共同问色')]:
        x=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(term=term,field=field,total=x['total'],items=[(v['id'],v['plan']['title']) for v in x['items']]))
    parents={}
    for folder in (TRAIN,PARENT):
        parent=read(folder/'server-receipt.json');v=c.request('/runs/'+parent['run_id']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==parent['receipt_sha256']
        parents[folder.name]=dict(id=v['run_id'],receipt=v['receipt_sha256'])
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,
        increment='统一偏移比共同问色分布多猜中3个首词，但整体KL较高。只用原53个训练家族逐家族留一拟合一个全局概率混合比例，在旧42物名上预测混合分布，和两个端点及同一比例错配物名比较。独立新物名复现另计；只区分错配与概率过于集中，不能认定记忆。'))
    print([(q['term'],q['total']) for q in queries],flush=True)

def close(token):
    validation=read(D/'validation.json');b=read(D/'browser.json')
    assert validation['questions']==b['rows']==88 and validation['native_logits']==88*151936
    assert validation['field_coordinates']==88*4*5120*2 and validation['sealed_coordinates']==42*151936 and validation['score_checks']==168
    assert len(b['checked'])==4 and not b['errors'] and b['empty']
    roles=common_roles()
    for n in ('material.json','fit-seal.json','forecast-seal.json','colour-summary.json','paired-results.jsonl','scores.json'):
        roles[n]='evidence'
    roles['fit.npz']='derived';roles['forecast.npz']='evidence';roles['color/opened.json']='evidence'
    for arm in ('word','color'):
        for n in ('output.log','calibration.json','native.json','vocab.json','native-answers.jsonl'):
            roles[arm+'/'+n]='log' if n=='output.log' else 'evidence'
        for n in ('vocab.json','native.json'):
            for f,h in read(D/arm/n)['files'].items():
                assert file_sha(D/arm/f)==h;roles[arm+'/'+f]='native_field'
    roles['next-history.json']='reproducibility'
    shutil.copyfile(__file__,D/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    for n in ('kv_bf_q14.py','long_color_binding.py','source_binding_resources.py'):
        shutil.copyfile(ROOT/'tests/glm5'/n,D/n);roles[n]='reproducibility'
    scripts=['full_request_shift.py','full_request_shift_review.py','full_request_shift_view.html','test_full_request_shift.cjs',
             'full_request_shift_report.py','neutral_lexicon_transfer_material.py','lexicon_specificity_history.py','lexicon_specificity_material.py',
             'unaided_colour_history.py','real_object_color_material.py','within_class_colour.py','b29_cache_review.py','build_object_colour_index.py']
    scripts+= [n for n in DEPS if '/' not in n]
    publish(D,WHY,roles,scripts,token)

def memo():
    from build_object_colour_index import lookup
    names=defaultdict(set)
    for q in read(D/'lookup.json'):names[q['name']].add(q['id'])
    for name,ids in names.items():
        with redirect_stdout(StringIO()) as out:lookup(name)
        rows=[json.loads(s) for s in out.getvalue().splitlines() if TITLE in s]
        assert {r['case'] for r in rows if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==ids
    finish(D,D,3268,TITLE,PAGE)
    print('Verified',len(names),'name lookups and',sum(map(len,names.values())),'case URLs.',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='memo':memo()
    else:{'next':next_history,'archive':close}[sys.argv[1]](sys.argv[2])
