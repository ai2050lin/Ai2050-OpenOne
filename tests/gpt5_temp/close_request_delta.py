"""Publish the sealed pair study and check retrieval back to each original question."""
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
import shutil

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, finish, publish
from request_delta_history import Client, D, EARLY, NATIVE, TARGET, TITLE, WHY, file_sha, read, save


def next_history(token):
    client = Client(token_file=token)
    hits = []
    for field, term in [('method','request-lexicon-specificity.v1')] + [('q',w) for w in ('非色词','颜色词义','细色词','非颜色词','请求差','词频匹配')]:
        result = client.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(field=field,term=term,total=result['total'],runs=[(r['id'],r['plan']['title']) for r in result['items']]))
    parents = {}
    for p in (EARLY,NATIVE,TARGET):
        original = read(p/'server-receipt.json')
        receipt = client.request('/runs/'+original['run_id']+'/receipt?verify=true')
        assert receipt['receipt_sha256']==original['receipt_sha256'] and receipt['readback_verified'] and not receipt['missing_core_roles']
        parents[p.name] = dict(run=receipt['run_id'],receipt=receipt['receipt_sha256'])
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=hits,parents=parents,
        question='同物名问色与问形状后，与物名配对的词汇轮廓变化，对细色词是否强于按训练背景匹配的非颜色词？'))
    print([(h['term'],h['total']) for h in hits],flush=True)


def archive(token):
    val = read(D/'validation.json')
    browser = read(D/'browser.json')
    assert val['rows']==browser['rows']==416 and val['held']==47
    assert val['prediction_checks']==2628 and val['native_coordinates']==1064960 and val['max_error']<1e-11
    assert len(browser['checked'])>=6 and browser['empty'] and not browser['errors']
    assert all(file_sha(ROOT/'tests/gpt5'/k)==v for k,v in read(D/'protocol.json')['analysis']['selection']['dependencies'].items())
    roles = common_roles()
    for name in ('material.json','capture.json','forecast-seal.json','forecasts.jsonl','components.json'):
        roles[name]='evidence'
    roles['paired-fields.npz']='native_field'
    roles['next-history.json']='reproducibility'
    shutil.copyfile(__file__,D/Path(__file__).name)
    roles[Path(__file__).name]='reproducibility'
    scripts = ('request_delta_study.py request_delta_inputs.py request_delta_predict.py request_delta_score.py request_delta_history.py '
               'request_delta_review.py request_delta_view.html test_request_delta.cjs early_fine_predict.py early_fine_history.py '
               'complete_spelling_history.py fine_spelling_history.py fine_request_history.py fine_colour_history.py two_frame_history.py '
               'unaided_colour_memory.py build_object_colour_index.py b29_cache_review.py').split()
    publish(D,WHY,roles,scripts,token)


def memo():
    from build_object_colour_index import lookup
    names = defaultdict(set)
    for row in read(D/'lookup.json'):
        names[row['name']].add(row['id'])
    for name, ids in names.items():
        with redirect_stdout(StringIO()) as buf:
            lookup(name)
        hits=[json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert {h['case'] for h in hits if h['model_measured'] and Path(h['replay'].split('#')[0]).is_file()} == ids, name
    finish(D,D,3264,TITLE,PAGE)
    print('Verified',len(names),'names and appended the paired study.',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='memo':
        memo()
    else:
        {'next':next_history,'archive':archive}[sys.argv[1]](sys.argv[2])
