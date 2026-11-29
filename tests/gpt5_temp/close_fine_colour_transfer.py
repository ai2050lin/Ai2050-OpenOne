"""Publish and read back only the completed, reproducible colour-word analysis."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fine_colour_history import D,TITLE,WHY,Client,read,save,file_sha
from unaided_colour_memory import lines
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, publish, finish, confirm_names

def next_question(token):
    client=Client(token_file=token)
    queries=[]
    for field,term in [('method','object-fine-colour-versus-shape-request.v1')]+[('q',s) for s in (
            '细色词','颜色与形状','颜色或形状','同前缀','请求词','相同物名','细分色词','色词粒度')]:
        r=client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    parents=[]
    for path in [D.parent/n for n in ('unaided_colour_shape_request_v1','colour_identity_request_join_v1','two_frame_typical_v1')]:
        a=read(path/'closeout.json')
        receipt=client.request('/runs/'+a['run']+'/receipt?verify=true')
        assert receipt['readback_verified'] and receipt['receipt_sha256']==a['receipt']
        parents.append(dict(folder=path.name,run=a['run'],receipt=a['receipt']))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,
        question='相同物名、等长且仅交换颜色和形状请求时，哪些细色词相对排序跨请求保留，问色多增加了什么？核验现有材料、读出与原先失败的行为门。'))

def archive(token):
    b=read(D/'browser.json');v=read(D/'validation.json')
    assert v['first_ids']==b['cases']==154 and v['forecast_targets']==60 and v['unchanged_after_retry']
    assert len(b['checked'])>=6 and not b['errors'] and b['empty']
    roles=common_roles()
    for n in ('panel.jsonl','lexicon.json','matches.json','items.jsonl','token-values.jsonl','forecast-from-0.jsonl','forecast-from-1.jsonl','capture.json','forecast-seal.json'):
        roles[n]='evidence'
    for n in ('wordnet-license.txt','capture-retry.json','next-history.json'):
        roles[n]='reproducibility'
    for n in read(D/'capture.json')['files']:
        roles[n]='native_field'
    a=Path(__file__)
    shutil.copyfile(a,D/a.name);roles[a.name]='reproducibility'
    scripts=('fine_colour_history.py fine_colour_transfer.py fine_colour_score.py fine_colour_readout.py fine_colour_resume.py fine_colour_review.py fine_colour_view.html test_fine_colour_transfer.cjs '
             'b39_color_readout.py two_frame_history.py unaided_colour_memory.py within_class_colour.py b29_cache_review.py build_object_colour_index.py').split()
    for n,h in read(D/'protocol.json')['analysis']['selection']['dependencies'].items():
        assert file_sha(ROOT/'tests/gpt5'/n)==h
    publish(D,WHY,roles,scripts,token)

def finalize():
    confirm_names(D,[r['noun'] for r in lines(D/'items.jsonl')],TITLE)
    finish(D,D,3259,TITLE,PAGE)
    for sub in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        p=D/sub
        if p.is_dir() and not p.is_symlink() and p.resolve().is_relative_to(D.resolve()) and not any(p.iterdir()):
            p.rmdir()
    print('Verified per-object index and canonical memo.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.action=='memo':finalize()
    else:{'next':next_question,'archive':archive}[a.action](a.token_file)
