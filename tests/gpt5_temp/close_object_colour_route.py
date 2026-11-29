"""Register the CPU findings and verify exact-name access before appending the sole memo."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from object_colour_route_readiness import D, TITLE, WHY, read, save
from object_colour_route_replay import PAGE


def archive(token_file):
    b = read(D / 'browser.json')
    assert b['items'] == 194 and b['empty'] and not b['errors'] and len(b['checked']) == 3
    assert read(D / 'validation.json')['original_arm_values'] == 776
    roles = common_roles() | {'freeze.json':'reproducibility', 'case-identity-amendment.json':'reproducibility',
        'discovery-questions.jsonl':'questions', 'pairs.jsonl':'evidence', 'b20-dose-fields.npz':'evidence'}
    scripts = ['object_colour_route_readiness.py', 'object_colour_route_dose.py', 'object_colour_route_identity.py',
        'object_colour_route_replay.py', 'choice_palette_view.html', 'test_object_colour_route_replay.cjs',
        'build_object_colour_index.py']
    publish(D, WHY, roles, scripts, token_file)


def memo():
    from build_object_colour_index import lookup

    by_name = defaultdict(set)
    for row in read(D / 'lookup.json'):
        by_name[row['name']].add(row['id'])
    assert len(by_name) == 95
    verified = {}
    for name, ids in by_name.items():
        with redirect_stdout(StringIO()) as f:
            lookup(name)
        matches = [json.loads(line) for line in f.getvalue().splitlines() if TITLE in line]
        assert {m['case'] for m in matches} == ids
        for match in matches:
            page, key = match['replay'].rsplit('#',1)
            assert Path(page).resolve() == (D / PAGE).resolve()
            assert unquote(key) == match['case'] and match['model_measured'] is True
        verified[name] = matches
    save(D / 'lookup-check.json', verified)
    finish(D, D, 3276, TITLE, PAGE)
    print('Verified', len(by_name), 'exact noun lookups and wrote the memo.', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'archive':
        archive(sys.argv[2])
    elif sys.argv[1] == 'memo':
        memo()
