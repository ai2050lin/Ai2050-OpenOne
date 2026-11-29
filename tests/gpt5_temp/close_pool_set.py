import json
import shutil
import sys
from contextlib import redirect_stdout
from io import StringIO
from close_sibling_capacity import ROOT,common_roles,publish,finish
from pool_set_colour import OUT,WHY,TITLE,work,read,lines
from pool_set_review import PAGE,render,report
from build_object_colour_index import lookup

def archive(token):
    w=work();assert read(w/'browser.json')==dict(checked=116,lockedScale=True,lookup=True,missing=True,errors=[])
    initial=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert initial['readback_verified'] and not initial['missing_core_roles']
    roles={v['path']:v['role'] for v in read(w/'artifacts.json')['files']}
    roles.update({v['name']:v['role'] for v in initial['artifacts']});roles.update(common_roles())
    for n in ('run_pool_set.py','close_pool_set.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    roles['interpretation.txt']='derived'
    publish(w,WHY,roles,['pool_set_colour.py','pool_set_score.py','pool_set_review.py','hydration_review.py','unaided_bilingual_view.html',
        'test_pool_set_replay.cjs','build_object_colour_index.py'],token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def complete():
    w=work()
    for name,n in [('台球 4 号',8),('pool ball 15',8),('Aramith Tournament TV Pro-Cup',30)]:
        out=StringIO()
        with redirect_stdout(out):lookup(name)
        found=[json.loads(row) for row in out.getvalue().splitlines() if TITLE in row]
        assert len(found)==n and all(r['model_measured'] and (w/PAGE).is_file() for r in found)
    finish(w,w,3221,TITLE,PAGE)
    ck=w/'generation-checkpoint.jsonl'
    if ck.exists():
        assert w.resolve().parent==(ROOT/'tests/gpt5/result/routine-work').resolve() and ck.resolve().is_relative_to(w.resolve())
        by={r['case_id']:(r['generated_ids'],r['eos']) for r in lines(w/'native-answers.jsonl')}
        assert {r['case_id']:(r['ids'],r['eos']) for r in lines(ck)}==by and len(by)==116
        count=ck.stat().st_size;ck.unlink();print('Removed verified redundant checkpoint bytes:',count)

from pathlib import Path
if __name__=='__main__':
    if sys.argv[1]=='render':render(work())
    elif sys.argv[1]=='report':report(work(),(work()/'interpretation.txt').read_text('utf8').strip())
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
