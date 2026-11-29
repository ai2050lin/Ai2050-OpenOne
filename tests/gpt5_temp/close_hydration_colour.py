"""Verify, submit, read back, and append exactly one canonical research record."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import ROOT, common_roles, publish, finish
from hydration_colour import OUT,REF,TITLE,WHY,read,lines,work
from hydration_review import PAGE,render,report
from build_object_colour_index import lookup

def archive(token):
    w=work();b=read(w/'browser.json')
    assert b==dict(checked=58,lockedScale=True,lookup=True,missing=True,errors=[])
    first=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert first['readback_verified'] and not first['missing_core_roles']
    roles={v['path']:v['role'] for v in read(w/'artifacts.json')['files']}
    roles.update({v['name']:v['role'] for v in first['artifacts']});roles.update(common_roles())
    for n in ('run_hydration_colour.py','close_hydration_colour.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    roles['interpretation.txt']='derived'
    publish(w,WHY,roles,['hydration_colour.py','hydration_score.py','hydration_review.py','unaided_bilingual_view.html','test_hydration_replay.cjs','build_object_colour_index.py'],token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def complete():
    w=work()
    for k,src in REF.items():
        for name in [*src[:3],src[2]+'·'+src[3]+'H2O']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(name)
            results=[json.loads(v) for v in buf.getvalue().splitlines() if TITLE in v]
            assert len(results)==(4 if '·' in name else 12)
            assert all(r['model_measured'] and Path(r['replay'].split('#')[0]).is_file() for r in results)
    finish(w,w,3218,TITLE,PAGE)
    aa={r['case_id']:r for r in lines(w/'native-answers.jsonl')}
    freed=0
    for stage in ('discovery','transfer'):
        ck=w/stage/'generation-checkpoint.jsonl'
        if ck.exists():
            assert w.resolve().parent==(ROOT/'tests/gpt5/result/routine-work').resolve() and ck.resolve().is_relative_to(w.resolve())
            represented=lines(ck)
            assert len(represented)==(30 if stage=='discovery' else 28) and all((r['ids'],r['eos'])==(aa[r['case_id']]['generated_ids'],aa[r['case_id']]['eos']) for r in represented)
            freed+=ck.stat().st_size;ck.unlink()
    print('All 16 name/formula queries verified; redundant checkpoint bytes cleaned:',freed)
if __name__=='__main__':
    if sys.argv[1]=='render':render(work())
    elif sys.argv[1]=='report':report(work(),(work()/'interpretation.txt').read_text('utf8').strip())
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
