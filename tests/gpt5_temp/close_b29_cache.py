"""Close the measured B29 cache study, including its failed calibration."""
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
from b29_colour_cache import D,SRC,TITLE,WHY,Client,read,save,file_sha
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles,publish,finish

def next_history(token):
    client=Client(token_file=token)
    queries=[]
    for field,term in [('method','unaided-b29-within-layout-cache.v1')]+[('q',s) for s in ('同一布局','同布局供体','缓存移植','B29/H14')]:
        r=client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=r['total'],items=[(v['id'],v['plan']['title']) for v in r['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,added='同一延长布局提供本题原生、阻断、旋转的逐层 K/V；先验收原生回写与未修改全词表，再检验来源。',metadata_only=True))
    print([(v['term'],v['total']) for v in queries],flush=True)

def archive(token):
    capture=read(D/'capture.json'); browser=read(D/'browser.json')
    assert browser['cases']==78 and len(browser['checked'])==6 and not browser['errors']
    assert read(D/'conclusion.json')['eligible']==0 and read(D/'validation.json')['full_vocab_rows']==624
    roles=common_roles()
    for name in ('frame.json','capture.json','tokens.json','cache-summary.json','next-history.json'):
        roles[name]='evidence'
    for name in ['prompt-cache.npz','first-step.json',*capture['files']]:
        roles[name]='native_field'
    roles.update({'reference-runtime.zip':'reproducibility','close_b29_cache.py':'reproducibility'})
    src=SRC/'sources.zip'
    assert file_sha(src)==read(D/'history.json')['parents']['head']['files']['sources.zip']
    shutil.copyfile(src,D/'reference-runtime.zip')
    shutil.copyfile(Path(__file__),D/'close_b29_cache.py')
    scripts='b29_colour_cache.py b29_cache_native.py b29_cache_metrics.py b29_cache_review.py b29_cache_view.html test_b29_cache.cjs build_object_colour_index.py b39_colour_continuation.py'.split()
    publish(D,WHY,roles,scripts,token)

def finalize():
    for noun in ('hill','gravel','cement'):
        capture=StringIO()
        with redirect_stdout(capture):lookup(noun)
        found=[json.loads(s) for s in capture.getvalue().splitlines() if TITLE in s]
        assert len({r['case'] for r in found})==2 and all(r['model_measured'] and Path(r['replay'].split('#')[0]).is_file() for r in found)
    finish(D,D,3249,TITLE,PAGE)
    for name in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        directory=D/name
        if directory.is_dir() and not directory.is_symlink() and directory.resolve().is_relative_to(D.resolve()) and not any(directory.iterdir()):
            directory.rmdir()
    print('Indexed 3 names × 2 prompts; canonical memo checked.',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='next':next_history(sys.argv[2])
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':finalize()
