"""Verify protocol artifacts and provide a deduplicated handoff to the paired-request study."""
import argparse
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
from early_fine_history import D,TARGET,REQUEST,NATIVE,Client,TITLE,WHY,read,save,file_sha
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles,publish,finish

def search(token):
    cl=Client(token_file=token);queries=[]
    for f,s in [('method','request-pair-fine-score-delta.v1')]+[('q',w) for w in ['请求差','颜色和形状','属性请求','物对特异','答前','细色词']]:
        v=cl.request('/runs?'+urlencode({f:s,'limit':100}));queries.append(dict(field=f,term=s,total=v['total'],ids=[(x['id'],x['plan']['title']) for x in v['items']]))
    parents={}
    for p in (NATIVE,REQUEST,TARGET):
        rid=read(p/'server-receipt.json')['run_id'];v=cl.request('/runs/'+rid+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==read(p/'server-receipt.json')['receipt_sha256']
        parents[p.name]=dict(run=rid,receipt=v['receipt_sha256'])
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,
          increment='以同一物名只改一次请求所产生的十四个完整词分数差为目标，与各臂分别预测、11基本色请求差和问前物名预测区分。拟用接收请求后且首词产生前的 B20 同末位配对残差检验物名依赖的请求效应。'))

def archive(token):
    v=read(D/'validation.json');b=read(D/'browser.json')
    assert b['rows']==v['rows']==416 and v['prediction_checks']==4512 and v['native_coordinate_checks']==4259840
    assert v['max_error']<1e-11 and b['empty'] and not b['errors'] and len(b['checked'])>=6
    assert all(file_sha(ROOT/'tests/gpt5'/k)==h for k,h in read(D/'protocol.json')['analysis']['selection']['dependencies'].items())
    roles=common_roles()
    for n in ('capture.json','material.json','forecast-seal.json','frozen-fits.json','forecasts.jsonl'):roles[n]='evidence'
    roles['early-fields.npz']='native_field';roles['next-history.json']='reproducibility'
    shutil.copyfile(Path(__file__),D/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    scripts=('early_fine_study.py early_fine_extract.py early_fine_predict.py early_fine_score.py early_fine_history.py '
             'early_fine_review.py early_fine_view.html test_early_fine.cjs complete_spelling_history.py fine_request_history.py '
             'fine_spelling_history.py fine_colour_history.py two_frame_history.py unaided_colour_memory.py build_object_colour_index.py b29_cache_review.py').split()
    publish(D,WHY,roles,scripts,token)

def memo():
    from build_object_colour_index import lookup
    all_names=defaultdict(set)
    for r in read(D/'lookup.json'):all_names[r['name']].add(r['id'])
    for name,ids in all_names.items():
        with redirect_stdout(StringIO()) as stream:lookup(name)
        hits=[json.loads(line) for line in stream.getvalue().splitlines() if TITLE in line]
        assert {h['case'] for h in hits if h['model_measured'] and Path(h['replay'].split('#')[0]).is_file()}==ids,name
    finish(D,D,3263,TITLE,PAGE)
    print('Verified all',len(all_names),'object-name lookups',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.action=='memo':memo()
    else:{'next':search,'archive':archive}[a.action](a.token_file)
