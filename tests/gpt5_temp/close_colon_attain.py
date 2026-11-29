"""Archive the four pilot state certificates and verify name-based replay."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
import argparse,json,shutil,sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from colon_attain import D,PARENT,WHY,TITLE,Client,read,rows,save,file_sha
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import publish,finish,common_roles

def search(token):
    c=Client(token_file=token);entries=[]
    for field,term in [('method','unaided-colon-reread-continuation.v1')]+[('q',w) for w in ('冒号续文','冒号位置','推迟报色','报色时机','改变第二词','自然续答')]:
        hit=c.request('/runs?'+urlencode({field:term,'limit':100}))
        entries.append(dict(term=term,field=field,total=hit['total'],items=[(r['id'],r['plan']['title']) for r in hit['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),metadata_only=True,queries=entries))
    print([(v['term'],v['total']) for v in entries])

def archive(token):
    browser=read(D/'browser.json');assert browser['cases']==len(browser['checked'])==4 and browser['empty'] and not browser['errors']
    assert read(D/'hardware-audit.json')['bit_exact']
    cap=read(D/'capture.json')
    roles=common_roles()|{n:'evidence' for n in ('frame.json','certificates.jsonl','capture.json','hardware-audit.json','pilot-cases.jsonl','next-history.json')}
    for n in cap['files']:roles[n]='native_field'
    for row in rows(D/'case_results.jsonl'):roles[row['fields']]='derived'
    ref=PARENT/'reference-runtime.zip';assert file_sha(ref)==read(D/'history.json')['hashes'][ref.name]
    shutil.copyfile(ref,D/ref.name);shutil.copyfile(Path(__file__),D/Path(__file__).name)
    roles[ref.name]=roles[Path(__file__).name]='reproducibility'
    scripts=('colon_attain.py colon_attain_native.py colon_attain_solver.py colon_attain_review.py colon_attain_gpu_check.py colon_attain_view.html test_colon_attain.cjs '
             'colon_source_dose.py colon_source_native.py colon_reread.py colon_reread_native.py neutral_colon_second.py neutral_colon_history.py neutral_colon_score.py '
             'b29_cache_metrics.py b29_cache_review.py b29_cache_native.py b29_within_layout.py b29_colour_cache.py b39_colour_continuation.py within_class_colour.py build_object_colour_index.py').split()
    publish(D,WHY,roles,scripts,token)
def finalize():
    for case in rows(D/'case_results.jsonl'):
        with redirect_stdout(StringIO()) as buf:lookup(case['noun'])
        hits=[json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert any(h['case']==case['case_id'] and h['model_measured'] and Path(h['replay'].split('#')[0]).is_file() for h in hits)
    finish(D,D,3254,TITLE,PAGE)
    for sub in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        f=D/sub
        if f.is_dir() and f.resolve().is_relative_to(D.resolve()) and not f.is_symlink() and not any(f.iterdir()):f.rmdir()
    print('Verified 4 name lookups and research phase.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['next','archive','memo']);p.add_argument('--token-file');a=p.parse_args()
    if a.stage=='memo':finalize()
    else:{'next':search,'archive':archive}[a.stage](a.token_file)
