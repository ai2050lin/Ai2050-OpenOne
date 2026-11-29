"""Submit the completed noun reread experiment, stream-verify its evidence and register the name index."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import argparse
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT)]
from colon_reread import D, PARENT, WHY, TITLE, read, save, file_sha, Client
from b29_cache_review import PAGE
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles, publish, finish


def search(token):
    client = Client(token_file=token)
    queries = [('method', 'unaided-colon-source-dose-matched.v1')]
    queries += [('q', term) for term in ('自然冒号', '冒号回读', '同幅来源', '物名回读', '句式词', '相邻来源')]
    entries = []
    for field, term in queries:
        hit = client.request('/runs?' + urlencode({field: term, 'limit': 100}))
        entries.append(dict(field=field, term=term, total=hit['total'],
                            items=[(x['id'], x['plan']['title']) for x in hit['items']]))
    save(D / 'next-history.json', dict(utc=datetime.now(timezone.utc).isoformat(), metadata_only=True, queries=entries))
    print([(x['term'], x['total']) for x in entries], flush=True)


def archive(token):
    view = read(D / 'browser.json')
    assert view['cases'] == 172 and not view['errors'] and view['empty']
    assert set(view['checked']) == set(read(D / 'view-check.json')['samples']) and len(view['rawChecked']) >= 2
    cap = read(D / 'capture.json')
    roles = common_roles() | {n:'evidence' for n in ('capture.json','frame.json','pilot.json','pilot-cases.jsonl','next-history.json')}
    roles.update({n:'native_field' for n in cap['files']})
    ref = PARENT / 'reference-runtime.zip'
    assert file_sha(ref) == read(D / 'history.json')['hashes'][ref.name]
    shutil.copyfile(ref, D / ref.name)
    shutil.copyfile(Path(__file__), D / 'close_colon_reread.py')
    for name in ('reference-runtime.zip','close_colon_reread.py'):
        roles[name] = 'reproducibility'
    names = ('colon_reread.py colon_reread_native.py colon_reread_review.py colon_reread_view.html test_colon_reread.cjs '
             'neutral_colon_second.py neutral_colon_history.py neutral_colon_score.py b29_cache_metrics.py b29_cache_review.py '
             'b29_cache_native.py b29_within_layout.py b29_colour_cache.py b39_colour_continuation.py within_class_colour.py '
             'build_object_colour_index.py').split()
    publish(D, WHY, roles, names, token)


def finalize():
    cases = {v['id']:v['name'] for v in read(D / 'lookup.json')}
    for case in read(D / 'browser.json')['checked']:
        with redirect_stdout(StringIO()) as buf:
            lookup(cases[case])
        found = [json.loads(line) for line in buf.getvalue().splitlines() if TITLE in line]
        assert any(x['case'] == case and x['model_measured'] and Path(x['replay'].split('#')[0]).is_file() for x in found)
    finish(D, D, 3252, TITLE, PAGE)
    duplicate = D / 'main-cases.jsonl'
    if duplicate.is_file() and duplicate.resolve().parent == D.resolve() and file_sha(duplicate) == file_sha(D / 'case_results.jsonl'):
        duplicate.unlink()
    for name in ('tmp/inductor', 'tmp/triton', 'tmp', 'browser-tmp'):
        tmp = D / name
        if tmp.is_dir() and tmp.resolve().is_relative_to(D.resolve()) and not tmp.is_symlink() and not any(tmp.iterdir()):
            tmp.rmdir()
    print('3D examples retrievable by name; unique research phase recorded.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['next','archive','memo'])
    parser.add_argument('--token-file')
    args = parser.parse_args()
    if args.stage == 'memo':
        finalize()
    elif args.stage == 'next':
        search(args.token_file)
    else:
        archive(args.token_file)
