"""Publish the within-layout study and verify retrieval and the unique research journal."""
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
from b29_within_layout import D,PARENT,WHY,TITLE,Client,read,save,file_sha
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles,publish,finish
from build_object_colour_index import lookup

def next_check(token,method,terms):
    c=Client(token_file=token)
    queries=[]
    for field,term in [('method',method)]+[('q',s) for s in terms]:
        r=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=r['total'],items=[(v['id'],v['plan']['title']) for v in r['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,metadata_only=True))
    print([(v['term'],v['total']) for v in queries],flush=True)

def archive(token):
    cap=read(D/'capture.json');pr=read(D/'pilot.json');v=read(D/'validation.json')
    assert read(D/'browser.json')['cases']==78 and read(D/'browser.json')['checked']==read(D/'view-check.json')['samples']
    assert v['full_vocab_rows']==8*read(D/'conclusion.json')['measured']
    roles=common_roles()|{n:'evidence' for n in ('frame.json','capture.json','tokens.json','cache-summary.json','pilot.json','pilot-cases.jsonl','next-history.json')}
    for n in [cap['cache'],pr['cache'],'first-step.json',*pr['files'],*cap['files']]:roles[n]='native_field'
    roles['reference-runtime.zip']='reproducibility';roles['close_b29_within.py']='reproducibility'
    ref=PARENT/'reference-runtime.zip';assert file_sha(ref)==read(D/'history.json')['artifacts'][ref.name]
    shutil.copyfile(ref,D/ref.name);shutil.copyfile(Path(__file__),D/'close_b29_within.py')
    names='b29_within_layout.py b29_within_native.py b29_within_review.py b29_cache_native.py b29_cache_metrics.py b29_cache_review.py b29_cache_view.html b29_colour_cache.py b39_colour_continuation.py test_b29_cache.cjs build_object_colour_index.py'.split()
    publish(D,WHY,roles,names,token)

def finalize():
    for noun in ('hill','gravel','cement'):
        with redirect_stdout(StringIO()) as buf:lookup(noun)
        found=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
        assert len({r['case'] for r in found})==2 and all(Path(r['replay'].split('#')[0]).is_file() for r in found)
    finish(D,D,3250,TITLE,PAGE)
    for name in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        path=D/name
        if path.is_dir() and not path.is_symlink() and path.resolve().is_relative_to(D.resolve()) and not any(path.iterdir()):path.rmdir()
    combined=D/'main-cases.jsonl'
    if combined.exists() and combined.resolve()==D.resolve()/'main-cases.jsonl' and not combined.is_symlink() and file_sha(combined)==file_sha(D/'case_results.jsonl'):
        print('Removed verified redundant JSONL bytes',combined.stat().st_size)
        combined.unlink()
    print('Index and GPT5 journal verified.')

if __name__=='__main__':
    if sys.argv[1]=='next':next_check(sys.argv[2],sys.argv[3],sys.argv[4:])
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':finalize()
