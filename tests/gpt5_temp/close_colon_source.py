"""Validate the original source comparison including its prespecified calibration stop."""
import argparse,json,shutil,sys
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from colon_source_dose import D,PARENT,WHY,TITLE,Client,read,save,file_sha
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import publish,finish,common_roles

def next_history(token):
    c=Client(token_file=token);queries=[]
    for field,term in [('method','unaided-colon-bf16-attainability.v1')]+[('q',t) for t in ('舍入台阶','剂量可达','标量缩放','共同剂量','等幅改变','冒号位置')]:
        res=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=res['total'],items=[(x['id'],x['plan']['title']) for x in res['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),metadata_only=True,queries=queries))
    print([(e['term'],e['total']) for e in queries],flush=True)

def archive(token):
    browser=read(D/'browser.json');cap=read(D/'capture.json');assert browser['cases']==172 and browser['empty'] and not browser['errors']
    assert set(browser['rawChecked'])==set(read(D/'view-check.json')['samples'])
    if not cap['pilot_pass']:assert browser['missing'] and cap['n']==4
    roles=common_roles()|{n:'evidence' for n in ('frame.json','capture.json','pilot.json','pilot-cases.jsonl','next-history.json')}
    for n in cap['files']:roles[n]='native_field'
    ref=PARENT/'reference-runtime.zip'
    assert file_sha(ref)==read(D/'history.json')['hashes'][ref.name]
    shutil.copyfile(ref,D/ref.name);shutil.copyfile(Path(__file__),D/Path(__file__).name)
    roles[ref.name]=roles[Path(__file__).name]='reproducibility'
    scripts=('colon_source_dose.py colon_source_native.py colon_source_review.py colon_source_view.html test_colon_source.cjs '
             'colon_reread.py colon_reread_native.py neutral_colon_second.py neutral_colon_history.py neutral_colon_score.py b29_cache_metrics.py '
             'b29_cache_review.py b29_cache_native.py b29_within_layout.py b29_colour_cache.py b39_colour_continuation.py within_class_colour.py build_object_colour_index.py').split()
    publish(D,WHY,roles,scripts,token)

def memo():
    browser=read(D/'browser.json');cases={v['id']:v for v in read(D/'lookup.json')}
    for case in browser['checked']+([browser['missing']] if browser['missing'] else []):
        r=cases[case]
        with redirect_stdout(StringIO()) as f:lookup(r['name'])
        hits=[json.loads(s) for s in f.getvalue().splitlines() if TITLE in s]
        assert any(h['case']==case and h['model_measured']==r['measured'] and Path(h['replay'].split('#')[0]).is_file() for h in hits)
    finish(D,D,3253,TITLE,PAGE)
    for name in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        target=D/name
        if target.is_dir() and target.resolve().is_relative_to(D.resolve()) and not target.is_symlink() and not any(target.iterdir()):target.rmdir()
    print('Checked object lookup for measured and missing records, Phase logged.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('next','archive','memo'));parser.add_argument('--token-file');args=parser.parse_args()
    if args.stage=='memo':memo()
    else:{'next':next_history,'archive':archive}[args.stage](args.token_file)
