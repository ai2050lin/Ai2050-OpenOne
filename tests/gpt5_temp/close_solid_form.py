"""Publish the score, old-question provenance and checked native replay for this run."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys

from close_sibling_capacity import ROOT, common_roles, publish, finish
from solid_form_review import PAGE, TITLE
from solid_form_test import OUT, WHY, SOURCE, read, lines, file_sha, work
from build_object_colour_index import lookup


def archive(token):
    w=work()
    b=read(w/'browser.json')
    assert b==dict(checked=83,new=71,old=12,lockedScale=True,lookup=True,empty=True,missingGate=True,errors=[])
    first=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert first['readback_verified'] and not first['missing_core_roles']
    roles={a['path']:a['role'] for a in read(w/'artifacts.json')['files']}
    roles.update({a['name']:a['role'] for a in first['artifacts']})
    roles.update(common_roles())
    for stage in ('main','transfer'):
        dest=f'{stage}-native.json'
        shutil.copyfile(w/stage/'native.json',w/dest)
        roles[dest]='reproducibility'
        assert all(file_sha(w/(stage+'-'+n))==h for n,h in read(w/dest)['files'].items())
    for name in ('run_solid_form.py','close_solid_form.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name)
        roles[name]='reproducibility'
    publish(w,WHY,roles,['solid_form_test.py','solid_form_material.py','solid_form_score.py','solid_form_review.py',
        'unaided_bilingual_view.html','test_solid_form_replay.cjs','build_object_colour_index.py'],token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')


def complete():
    w=work()
    for k,src in SOURCE.items():
        for name in src[:3]:
            found=StringIO()
            with redirect_stdout(found):lookup(name)
            results=[json.loads(x) for x in found.getvalue().splitlines() if TITLE in x]
            expected=14 if k=='nitrate' else 6 if k in ('citric','ribo') else 12
            assert len({r['case'] for r in results})==expected
            assert all(r['model_measured'] and Path(r['replay'].split('#')[0]).is_file() for r in results)
    finish(w,w,3217,TITLE,PAGE)
    expected={r['case_id']:r for r in lines(w/'native-answers.jsonl')}
    score={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    freed=0
    for stage in ('main','transfer'):
        ck=w/stage/'generation-checkpoint.jsonl'
        raw=w/(stage+'-raw.jsonl')
        for p in (ck,raw):
            if not p.exists():continue
            assert w.resolve().parent==(ROOT/'tests/gpt5/result/routine-work').resolve() and p.resolve().is_relative_to(w.resolve())
            part=lines(p)
            assert len(part)==(56 if stage=='main' else 15)
            if p==ck:
                assert all((x['ids'],x['eos'])==(expected[x['case_id']]['generated_ids'],expected[x['case_id']]['eos']) for x in part)
            else:assert all(x==score[x['case_id']] for x in part)
            freed+=p.stat().st_size
            p.unlink()
    print('Verified alias retrieval and one GPT5 memo. Bytes of verified duplicate intermediates removed:',freed)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
