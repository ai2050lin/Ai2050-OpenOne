"""Publish calibrated request diagnostics and verify the lookup for every physical name."""
import argparse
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
from fine_request_history import D,FINE,TITLE,WHY,Client,read,save,file_sha
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles,publish,finish
from unaided_colour_memory import lines

def search(token):
    cl=Client(token_file=token);queries=[]
    for field,term in [('method','fine-colour-request-spelling-transfer.v1')]+[('q',w) for w in ('细色词','词形','大小写','前导空格','不同拼写','原生首词','形状请求')]:
        v=cl.request('/runs?'+urlencode({field:term,'limit':100}));queries.append(dict(field=field,term=term,total=v['total'],items=[(x['id'],x['plan']['title']) for x in v['items']]))
    panel_roots=[FINE,D.parent/'b39_color_prefix_audit_v1']
    parents={}
    for folder in panel_roots:
        a=read(folder/'closeout.json');k=a.get('run') or a.get('id') or a.get('run_id')
        if not k:
            meta=read(folder/'server-receipt.json') if (folder/'server-receipt.json').is_file() else None
            if not meta:
                continue
            k=meta['run_id']
        rec=cl.request('/runs/'+k+'/receipt?verify=true')
        assert rec['readback_verified'] and not rec['missing_core_roles']
        parents[folder.name]=dict(run=k,receipt=rec['receipt_sha256'])
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,parents=parents,
        question='固定同物、同请求和 14 个词义，只换完整可对齐的大小写与空格拼写，同物细色词排序能否跨拼写复现？',
        increment='已有显式蓝黄档案的格式归因与无档案 14 个小写词的请求对比核对。新检验同词不同实际表面形式的作用，不再重复原 11 色或小写请求效应。'))

def archive(token):
    v=read(D/'validation.json');b=read(D/'browser.json');assert v['cases']==b['questions']==496 and b['cases']==600 and len(b['checked'])>=10 and b['empty'] and not b['errors']
    assert v['verified_states']==312 and read(D/'capture.json')['passed']
    roles=common_roles()
    for n in ('readouts.jsonl','forecasts.jsonl','material.json','reference.jsonl','panel.jsonl','matches.json','lexicon.json','forecast-seal.json','target-fits.json','capture.json'):
        roles[n]='evidence'
    roles['answer-states.npz']='native_field'
    for n in ('wordnet-license.txt','next-history.json'):roles[n]='reproducibility'
    shutil.copyfile(FINE/'wordnet-license.txt',D/'wordnet-license.txt')
    a=Path(__file__);shutil.copyfile(a,D/a.name);roles[a.name]='reproducibility'
    scripts=('fine_request_study.py fine_request_history.py fine_request_readout.py fine_request_score.py fine_request_review.py fine_request_view.html test_fine_request.cjs '
            'fine_colour_history.py b39_color_readout.py two_frame_history.py unaided_colour_memory.py b29_cache_review.py build_object_colour_index.py').split()
    deps=read(D/'protocol.json')['analysis']['selection']['dependencies']
    assert all(file_sha(ROOT/'tests/gpt5'/n)==h for n,h in deps.items())
    publish(D,WHY,roles,scripts,token)
def finalize():
    from build_object_colour_index import lookup
    indexed=defaultdict(set)
    for q in read(D/'lookup.json'):indexed[q['name']].add(q['id'])
    for name,ids in indexed.items():
        with redirect_stdout(StringIO()) as f:lookup(name)
        hits=[json.loads(l) for l in f.getvalue().splitlines() if TITLE in l]
        assert {h['case'] for h in hits if h['model_measured'] and Path(h['replay'].split('#')[0]).is_file()}==ids
    finish(D,D,3260,TITLE,PAGE)
    for sub in ('tmp','browser-tmp'):
        p=D/sub
        if p.is_dir() and not p.is_symlink() and p.resolve().is_relative_to(D.resolve()) and not any(p.iterdir()):p.rmdir()
    print('Checked',len(indexed),'unique nouns; appended to the single research journal.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.phase=='memo':finalize()
    else:{'next':search,'archive':archive}[a.phase](a.token_file)
