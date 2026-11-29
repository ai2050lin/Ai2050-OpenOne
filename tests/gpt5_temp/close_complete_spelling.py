"""Archive the native conditional word fields and check their case and noun indices."""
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
from complete_spelling_history import D,SPELL,REQUEST,FINE,TITLE,WHY,Client,read,save,file_sha
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles,publish,finish

def search(token):
    c=Client(token_file=token);queries=[]
    for field,word in [('method','fine-colour-early-state-forecast.v1')]+[('q',q) for q in ('细色词','提问前','物名状态','静态嵌入','同物异请求','拼写基线')]:
        v=c.request('/runs?'+urlencode({field:word,'limit':100}));queries.append(dict(field=field,term=word,total=v['total'],ids=[(x['id'],x['plan']['title']) for x in v['items']]))
    parents={}
    for folder in (SPELL,REQUEST,FINE):
        a=read(folder/'closeout.json');r=c.request('/runs/'+a['run']+'/receipt?verify=true')
        assert r['readback_verified'] and r['receipt_sha256']==a['receipt'] and not r['missing_core_roles']
        parents[folder.name]=dict(run=a['run'],receipt=a['receipt'])
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,
         question='只用物名出现时已有的状态，能否预报完整十四词中扣除基本色、词形和静态嵌入后的物名差异？',
         increment='已有早期基本色标签、同物跨请求，以及答前细色词拼写测量。新检验早位置对新家族后续完整词相对概率的预测增量，沿用原始四位置和词形、等预算基线。'))

def archive(token):
    val=read(D/'validation.json');b=read(D/'browser.json');cap=read(D/'capture.json')
    assert cap['passed'] and b['empty'] and not b['errors'] and val['cases']==b['rows']==600 and len(b['tested'])>=5
    assert val['scores']==312*28 and val['native_sequences']==1560 and val['anchors']==7 and val['family_recomputed']==752
    deps=read(D/'protocol.json')['analysis']['selection']['dependencies'];assert all(file_sha(ROOT/n)==sha for n,sha in deps.items())
    roles=common_roles()
    for n in ('material.json','sentinels.json','capture.json','forecasts.jsonl','forecast-seal.json','family-metrics.jsonl'):roles[n]='evidence'
    for n in cap['files']:roles[n]='native_field'
    for n in ('next-history.json','wordnet-license.txt'):roles[n]='reproducibility'
    shutil.copyfile(FINE/'wordnet-license.txt',D/'wordnet-license.txt')
    for p in (Path(__file__),ROOT/'tests/glm5/kv_bf_q14.py',ROOT/'tests/glm5/long_color_binding.py',ROOT/'tests/glm5/source_binding_resources.py'):
        shutil.copyfile(p,D/p.name);roles[p.name]='reproducibility'
    scripts=('complete_spelling_study.py complete_spelling_run.py complete_spelling_score.py complete_spelling_review.py '
             'complete_spelling_history.py complete_spelling_view.html test_complete_spelling.cjs fine_request_score.py '
             'fine_request_history.py fine_spelling_history.py fine_colour_history.py two_frame_history.py unaided_colour_memory.py '
             'build_object_colour_index.py b29_cache_review.py').split()
    publish(D,WHY,roles,scripts,token)

def finalize():
    from build_object_colour_index import lookup
    indexed=defaultdict(set)
    for r in read(D/'lookup.json'):indexed[r['name']].add(r['id'])
    for name,ids in indexed.items():
        with redirect_stdout(StringIO()) as stream:lookup(name)
        hits=[json.loads(l) for l in stream.getvalue().splitlines() if TITLE in l]
        assert {r['case'] for r in hits if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==ids,name
    finish(D,D,3262,TITLE,PAGE)
    print('Verified noun lookup:',len(indexed),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.action=='memo':finalize()
    else:{'next':search,'archive':archive}[a.action](a.token_file)
