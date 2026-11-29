"""Publish the lexical material gate and confirm same-case replay and next-stage deduplication."""
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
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
from lexicon_specificity_history import Client, D, PREVIOUS, TARGET, TITLE, WHY, read, save, file_sha


def search(token):
    c=Client(token_file=token);hits=[]
    for field,term in [('method','neutral-word-request-background.v1')]+[('q',s) for s in ('中性词汇背景','不指定属性','颜色请求','自由联想','物名联想','细色词','词汇背景','相同物名')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(term=term,field=field,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    parents={}
    for folder in (PREVIOUS,TARGET):
        old=read(folder/'server-receipt.json');r=c.request('/runs/'+old['run_id']+'/receipt?verify=true')
        assert r['readback_verified'] and r['receipt_sha256']==old['receipt_sha256'] and not r['missing_core_roles']
        parents[folder.name]=dict(run=r['run_id'],receipt=r['receipt_sha256'])
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=hits,parents=parents,
        increment='仅在开放发现家族测量一个请求词从 color 改为 word 怎样改变参照词的答前概率与匹配容量；原参照明确要求回答基本色，不能作为任务无关背景。'))
    print([(q['term'],q['total']) for q in hits],flush=True)


def archive(token):
    v=read(D/'validation.json');b=read(D/'browser.json')
    assert b['rows']==v['questions']==520 and len(b['checked'])>=5 and b['empty'] and not b['errors']
    assert v['names']==104 and v['fields']==159 and v['exact_native']==6201 and v['possible_without_buckets']==8 and v['max_error']<1.e-9
    assert all(file_sha(ROOT/'tests/gpt5'/n)==sha for n,sha in read(D/'protocol.json')['analysis']['selection']['dependencies'].items())
    roles=common_roles()
    for n in ('population.json','lexicons.json','lexicon-seal.json','fit.json','match-audit.json'):roles[n]='evidence'
    if (D/'pairs.jsonl').stat().st_size:roles['pairs.jsonl']='evidence'
    roles['raw-words.npz']='native_field'
    roles['next-history.json']=roles['wordnet-license.txt']='reproducibility'
    shutil.copyfile(__file__,D/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    scripts=('lexicon_specificity_history.py lexicon_specificity_material.py lexicon_specificity_score.py lexicon_specificity_study.py '
             'lexicon_specificity_review.py lexicon_specificity_view.html test_lexicon_specificity.cjs request_delta_history.py early_fine_history.py '
             'complete_spelling_history.py fine_spelling_history.py fine_request_history.py fine_colour_history.py two_frame_history.py '
             'unaided_colour_memory.py build_object_colour_index.py b29_cache_review.py').split()
    publish(D,WHY,roles,scripts,token)


def memo():
    from build_object_colour_index import lookup
    names=defaultdict(set)
    for r in read(D/'lookup.json'):names[r['name']].add(r['id'])
    for name,ids in names.items():
        with redirect_stdout(StringIO()) as buf:lookup(name)
        rows=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
        assert {r['case'] for r in rows if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==ids
    finish(D,D,3265,TITLE,PAGE)
    print('Verified all',len(names),'names, 520 case links and the journal entry.',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='memo':memo()
    else:{'next':search,'archive':archive}[sys.argv[1]](sys.argv[2])
