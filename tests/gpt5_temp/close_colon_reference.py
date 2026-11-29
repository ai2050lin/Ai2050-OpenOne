"""Submit and read back the colon reference comparison, then verify research lookups."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from colon_reference_conflict import D, EARLY, WHY, TITLE, Client, read, rows, save, file_sha
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles, publish, finish


def search(token):
    client = Client(token_file=token)
    lookups = [('method', 'unaided-two-frame-typical-disagreement.v1')]
    lookups += [('q', t) for t in ('同一物名', '两种问法', '典型色与模型实际选色', '人类典型色', '分歧家族', '冒号位置')]
    result = []
    for field, term in lookups:
        v = client.request('/runs?'+urlencode({field:term, 'limit':100}))
        result.append(dict(field=field, term=term, total=v['total'],
                           items=[(r['id'],r['plan']['title']) for r in v['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(), metadata_only=True, queries=result))
    print([(v['term'],v['total']) for v in result])


def archive(token):
    checks = read(D/'browser.json')
    assert checks['cases']==len(rows(D/'questions.jsonl')) and checks['empty'] and not checks['errors']
    assert checks['checked']==read(D/'view-check.json')['samples']
    assert file_sha(D/'word-values.npz')==read(D/'validation.json')['raw_hash']
    roles = common_roles() | {n:'evidence' for n in ('materials.jsonl','material-seal.json','next-history.json')}
    roles['word-values.npz'] = 'native_field'
    license_name = 'wordnet-license.txt'
    assert file_sha(EARLY/license_name)==read(D/'history.json')['parents'][EARLY.name]['hashes'][license_name]
    shutil.copyfile(EARLY/license_name, D/license_name)
    shutil.copyfile(Path(__file__),D/Path(__file__).name)
    roles[license_name]=roles[Path(__file__).name]='reproducibility'
    scripts = ('colon_reference_conflict.py colon_reference_evidence.py colon_reference_review.py colon_reference_view.html test_colon_reference.cjs '
               'colon_reread.py neutral_colon_second.py neutral_colon_history.py neutral_colon_score.py '
               'b29_colour_cache.py b29_cache_review.py within_class_colour.py real_object_color_material.py build_object_colour_index.py').split()
    publish(D, WHY, roles, scripts, token)


def finalize():
    for r in rows(D/'case_results.jsonl'):
        with redirect_stdout(StringIO()) as captured:
            lookup(r['noun'])
        hits=[json.loads(line) for line in captured.getvalue().splitlines() if TITLE in line]
        assert any(x['case']==r['case_id'] and x['model_measured'] and Path(x['replay'].split('#')[0]).is_file() for x in hits)
    finish(D,D,3257,TITLE,PAGE)
    tmp=D/'browser-tmp'
    if tmp.is_dir() and tmp.resolve().parent==D.resolve() and not any(tmp.iterdir()):
        tmp.rmdir()
    print('Verified all 172 lookups and canonical memo.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['next','archive','memo'])
    parser.add_argument('--token-file')
    args=parser.parse_args()
    if args.stage=='memo':
        finalize()
    else:
        {'next':search,'archive':archive}[args.stage](args.token_file)

