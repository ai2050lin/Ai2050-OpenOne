"""Archive the three genuine continuations and verify retrieval by the real noun."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from colon_continuation import D,PARENT,WHY,TITLE,Client,read,rows,save,file_sha
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import publish,finish,common_roles

def search(token):
    c=Client(token_file=token);entries=[]
    query=[('method','unaided-colon-cache-word-cross.v1')]+[('q',w) for w in ('冒号缓存','相同第二词','第三词','键值与词','冒号位置','同一延长前缀')]
    for field,term in query:
        hit=c.request('/runs?'+urlencode({field:term,'limit':100}))
        entries.append(dict(term=term,field=field,total=hit['total'],items=[(r['id'],r['plan']['title']) for r in hit['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),metadata_only=True,queries=entries))
    print([(v['term'],v['total']) for v in entries])

def archive(token):
    browser=read(D/'browser.json');checks=read(D/'view-check.json')
    assert set(browser['checked'])=={s['id'] for s in checks['samples']} and browser['empty'] and not browser['errors']
    cap=read(D/'capture.json')
    roles=common_roles()|{n:'evidence' for n in ('frame.json','capture.json','pilot.json','pilot-cases.jsonl','next-history.json')}
    for n in cap['files']:roles[n]='native_field'
    ref=PARENT/'reference-runtime.zip';assert file_sha(ref)==read(D/'history.json')['parents'][PARENT.name]['hashes'][ref.name]
    shutil.copyfile(ref,D/ref.name);shutil.copyfile(Path(__file__),D/Path(__file__).name)
    roles[ref.name]=roles[Path(__file__).name]='reproducibility'
    scripts=('colon_continuation.py colon_continuation_native.py colon_continuation_score.py colon_continuation_review.py colon_continuation_view.html test_colon_continuation.cjs '
             'colon_reread.py colon_reread_native.py neutral_colon_second.py neutral_colon_history.py neutral_colon_score.py '
             'b29_cache_metrics.py b29_cache_review.py b29_cache_native.py b29_within_layout.py b29_colour_cache.py b39_colour_continuation.py b39_continuation_score.py unaided_colour_answer_parser.py within_class_colour.py build_object_colour_index.py').split()
    publish(D,WHY,roles,scripts,token)
def finalize():
    cases=rows(D/'case_results.jsonl')
    for r in cases:
        with redirect_stdout(StringIO()) as buf:lookup(r['noun'])
        hit=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
        assert any(x['case']==r['case_id'] and x['model_measured']==bool(r['arms']) and Path(x['replay'].split('#')[0]).is_file() for x in hit)
    finish(D,D,3255,TITLE,PAGE)
    for sub in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        f=D/sub
        if f.is_dir() and f.resolve().is_relative_to(D.resolve()) and not f.is_symlink() and not any(f.iterdir()):f.rmdir()
    print('Verified',len(cases),'name lookups and canonical memo.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.stage=='memo':finalize()
    else:{'next':search,'archive':archive}[a.stage](a.token_file)
