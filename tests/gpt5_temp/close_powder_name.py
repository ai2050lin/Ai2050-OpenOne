"""Check the real question replay and archive all old/new row provenance."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import ROOT,common_roles,publish,finish
from powder_name import OUT,REF,TITLE,WHY,fullname,read,lines,work
from powder_name_review import PAGE,render,report
from build_object_colour_index import lookup

def archive(token):
    w=work();assert read(w/'browser.json')==dict(checked=56,lockedScale=True,lookup=True,missing=True,errors=[])
    first=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert first['readback_verified'] and not first['missing_core_roles']
    roles={v['path']:v['role'] for v in read(w/'artifacts.json')['files']}
    roles.update({v['name']:v['role'] for v in first['artifacts']});roles.update(common_roles())
    for n in ('run_powder_name.py','close_powder_name.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    roles['interpretation.txt']='derived'
    publish(w,WHY,roles,['powder_name.py','powder_name_score.py','powder_name_review.py','hydration_review.py','unaided_bilingual_view.html','test_hydration_replay.cjs','build_object_colour_index.py'],token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def complete():
    w=work()
    for k,src in REF.items():
        for name,n in [(x,14) for x in src[:3]]+[(fullname(k,'0'),6),(fullname(k,src[3]),6),(src[2]+'·'+src[3]+'H2O',6)]:
            buf=StringIO()
            with redirect_stdout(buf):lookup(name)
            found=[json.loads(v) for v in buf.getvalue().splitlines() if TITLE in v]
            assert len(found)==n and all(r['model_measured'] and Path(r['replay'].split('#')[0]).is_file() for r in found)
    finish(w,w,3220,TITLE,PAGE);answers={r['case_id']:r for r in lines(w/'native-answers.jsonl')};ck=w/'new/generation-checkpoint.jsonl';size=0
    if ck.exists():
        assert w.resolve().parent==(ROOT/'tests/gpt5/result/routine-work').resolve() and ck.resolve().is_relative_to(w.resolve())
        rows=lines(ck);assert len(rows)==32 and all((r['ids'],r['eos'])==(answers[r['case_id']]['generated_ids'],answers[r['case_id']]['eos']) for r in rows)
        size=ck.stat().st_size;ck.unlink()
    print('24 alias queries checked. Removed duplicate checkpoint bytes:',size)
if __name__=='__main__':
    if sys.argv[1]=='render':render(work())
    elif sys.argv[1]=='report':report(work(),(work()/'interpretation.txt').read_text('utf8').strip())
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
