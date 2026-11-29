"""Close the crossed third-token experiment through the official archive."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from colon_cache_cross import D,PARENT,WHY,TITLE,Client,read,rows,save,file_sha
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import publish,finish,common_roles

def search(token):
    c=Client(token_file=token);data=[]
    for field,term in [('method','unaided-colon-reference-conflict.v1')]+[('q',w) for w in ('物名回读','冒号位置','错误偏好','实物分歧','典型色与跨图','同物预测的颜色','资料参照')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}));data.append(dict(field=field,term=term,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),metadata_only=True,queries=data));print([(v['term'],v['total']) for v in data])
def archive(token):
    cap=read(D/'capture.json');b=read(D/'browser.json')
    assert b['empty'] and not b['errors'] and set(b['checked'])=={v['id'] for v in read(D/'view-check.json')['samples']}
    roles=common_roles()|{n:'evidence' for n in ('frame.json','capture.json','pilot.json','pilot-cases.jsonl','next-history.json')}
    for n in cap['files']:roles[n]='native_field'
    ref=PARENT/'reference-runtime.zip';assert file_sha(ref)==read(D/'history.json')['parents'][PARENT.name]['hashes'][ref.name]
    shutil.copyfile(ref,D/ref.name);shutil.copyfile(Path(__file__),D/Path(__file__).name)
    roles[ref.name]=roles[Path(__file__).name]='reproducibility'
    scripts=('colon_cache_cross.py colon_cache_cross_native.py colon_cache_cross_metrics.py colon_cache_cross_review.py colon_cache_cross_view.html test_colon_cache_cross.cjs '
        'colon_continuation.py colon_continuation_native.py colon_continuation_score.py colon_reread.py colon_reread_native.py neutral_colon_second.py neutral_colon_history.py neutral_colon_score.py '
        'b29_cache_metrics.py b29_cache_review.py b29_cache_native.py b29_within_layout.py b29_colour_cache.py b39_colour_continuation.py b39_continuation_score.py unaided_colour_answer_parser.py within_class_colour.py build_object_colour_index.py').split()
    publish(D,WHY,roles,scripts,token)
def finalize():
    cases=rows(D/'case_results.jsonl')
    for r in cases:
        with redirect_stdout(StringIO()) as buf:lookup(r['noun'])
        hit=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
        assert any(x['case']==r['case_id'] and x['model_measured']==bool(r['fields']) and Path(x['replay'].split('#')[0]).is_file() for x in hit)
    finish(D,D,3256,TITLE,PAGE)
    for sub in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        f=D/sub
        if f.is_dir() and f.resolve().is_relative_to(D.resolve()) and not f.is_symlink() and not any(f.iterdir()):f.rmdir()
    print('Verified',len(cases),'name lookups and canonical memo.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.stage=='memo':finalize()
    else:{'next':search,'archive':archive}[a.stage](a.token_file)
