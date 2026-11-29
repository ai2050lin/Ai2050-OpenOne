from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import ROOT,common_roles,publish,finish
from jersey_country import OUT,WHY,TITLE,work,read,lines,file_sha
from jersey_country_review import PAGE,SEARCHES,render,report
from build_object_colour_index import lookup

def archive(token):
    w=work()
    assert read(w/'browser.json')==dict(checked=56,lockedScale=True,lookup=True,missing=True,errors=[])
    initial=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert initial['readback_verified'] and not initial['missing_core_roles']
    roles={v['path']:v['role'] for v in read(w/'artifacts.json')['files']}
    roles.update({v['name']:v['role'] for v in initial['artifacts']})
    roles.update(common_roles())
    for n in ('run_jersey_country.py','close_jersey_country.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n)
        roles[n]='reproducibility'
    shutil.copyfile(w/'new/native.json',w/'new-generation.json')
    roles.update({'interpretation.txt':'derived','replay-profile.json':'reproducibility','new-generation.json':'reproducibility'})
    scripts=['jersey_country.py','jersey_country_score.py','jersey_country_review.py','jersey_review.py','hydration_review.py',
             'unaided_bilingual_view.html','test_pool_set_replay.cjs','build_object_colour_index.py']
    publish(w,WHY,roles,scripts,token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def complete():
    w=work()
    for name,n in SEARCHES:
        out=StringIO()
        with redirect_stdout(out):lookup(name)
        found=[json.loads(row) for row in out.getvalue().splitlines() if TITLE in row]
        assert len(found)==n and all(r['model_measured'] and Path(r['replay'].split('#')[0]).is_file() for r in found)
    finish(w,w,3223,TITLE,PAGE)
    d=w/'new'
    if not d.exists():return
    assert w.resolve().parent==(ROOT/'tests/gpt5/result/routine-work').resolve() and d.resolve()==w.resolve()/'new'
    qs=[q for q in lines(w/'questions.jsonl') if not q['source_run']]
    keys={q['case_id'] for q in qs}
    aa=[r for r in lines(w/'native-answers.jsonl') if r['case_id'] in keys]
    assert len(qs)==len(aa)==35
    meta=read(w/'new-generation.json')
    files=['questions.jsonl','native-answers.jsonl','generation-checkpoint.jsonl','native.json',*meta['files']]
    for n in files:
        f=d/n
        assert f.resolve()==d.resolve()/n
        if not f.exists():continue
        if n in meta['files']:assert file_sha(f)==meta['files'][n]==file_sha(w/('new-'+n))
        elif n=='native.json':assert file_sha(f)==file_sha(w/'new-generation.json')
        elif n=='questions.jsonl':assert lines(f)==qs
        elif n=='native-answers.jsonl':assert lines(f)==aa
        else:assert [(r['case_id'],r['ids'],r['eos']) for r in lines(f)]==[(r['case_id'],r['generated_ids'],r['eos']) for r in aa]
    size=0
    for n in files:
        f=d/n
        if f.exists():
            size+=f.stat().st_size
            f.unlink()
    if not any(d.iterdir()):d.rmdir()
    print('Verified duplicate bytes removed',size,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='render':render(work())
    elif sys.argv[1]=='report':report(work(),(work()/'interpretation.txt').read_text('utf8').strip())
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
