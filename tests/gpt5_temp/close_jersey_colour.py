from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import ROOT,common_roles,publish,finish
from jersey_colour import OUT,WHY,TITLE,work,read,lines
from jersey_review import PAGE,SEARCHES,render,report
from build_object_colour_index import lookup

def archive(token):
    w=work()
    assert read(w/'browser.json')==dict(checked=42,lockedScale=True,lookup=True,missing=True,errors=[])
    initial=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert initial['readback_verified'] and not initial['missing_core_roles']
    roles={v['path']:v['role'] for v in read(w/'artifacts.json')['files']}
    roles.update({v['name']:v['role'] for v in initial['artifacts']}); roles.update(common_roles())
    for n in ('run_jersey_colour.py','close_jersey_colour.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    roles.update({'interpretation.txt':'derived','replay-profile.json':'reproducibility'})
    publish(w,WHY,roles,['jersey_colour.py','jersey_score.py','jersey_review.py','hydration_review.py','unaided_bilingual_view.html','test_pool_set_replay.cjs','build_object_colour_index.py'],token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def complete():
    w=work()
    for name,n in SEARCHES:
        out=StringIO()
        with redirect_stdout(out):lookup(name)
        found=[json.loads(row) for row in out.getvalue().splitlines() if TITLE in row]
        assert len(found)==n and all(r['model_measured'] and Path(r['replay'].split('#')[0]).is_file() for r in found)
    finish(w,w,3222,TITLE,PAGE)
    ck=w/'generation-checkpoint.jsonl'
    if ck.exists():
        assert w.resolve().parent==(ROOT/'tests/gpt5/result/routine-work').resolve() and ck.resolve().is_relative_to(w.resolve())
        original={r['case_id']:(r['generated_ids'],r['eos']) for r in lines(w/'native-answers.jsonl')}
        assert {r['case_id']:(r['ids'],r['eos']) for r in lines(ck)}==original and len(original)==42
        size=ck.stat().st_size;ck.unlink();print('Verified redundant checkpoint bytes removed:',size)

if __name__=='__main__':
    if sys.argv[1]=='render':render(work())
    elif sys.argv[1]=='report':report(work(),(work()/'interpretation.txt').read_text('utf8').strip())
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
