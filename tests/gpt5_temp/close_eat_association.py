"""Publish derived EAT scores and verify the archived original-question lookup."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from eat_association_colour import D, TITLE, WHY, read, save
from eat_association_replay import PAGE


def archive(token):
    browser = read(D / 'browser.json')
    assert browser['items'] == 88 and len(browser['checked']) == 3
    assert browser['empty'] and not browser['errors']
    roles = common_roles() | {
        'source-preview.json': 'reproducibility',
        'source-parser-amendment.json': 'reproducibility',
        'serialization-amendment.json': 'reproducibility',
        'freeze.json': 'reproducibility',
        'capacity.json': 'evidence',
        'material-lock.json': 'reproducibility',
        'fit-result.json': 'evidence',
        'forecast-evaluation.json': 'evidence',
        'per-item-scores.json': 'evidence',
    }
    scripts = [
        'eat_association_colour.py', 'eat_association_score.py',
        'eat_term_label_review.py', 'eat_score_serialization.py', 'eat_association_replay.py',
        'choice_palette_view.html', 'test_choice_palette_replay.cjs',
        'build_object_colour_index.py', 'human_free_association_colour.py',
        'full_request_shift_score.py',
    ]
    publish(D, WHY, roles, scripts, token)


def close():
    from build_object_colour_index import lookup

    by_case = {}
    for row in read(D / 'lookup.json'):
        name = row['name']
        buffer = StringIO()
        with redirect_stdout(buffer):
            lookup(name)
        hits = [json.loads(line) for line in buffer.getvalue().splitlines() if TITLE in line]
        hit = next(h for h in hits if h['case'] == row['id'])
        page, anchor = hit['replay'].rsplit('#', 1)
        assert Path(page).resolve() == (D / PAGE).resolve() and unquote(anchor) == row['id']
        assert hit['model_measured'] is True
        by_case[row['id']] = hit
    assert len(by_case) == 88
    save(D / 'lookup-check.json', by_case)
    finish(D, D, 3275, TITLE, PAGE)


if __name__ == '__main__':
    if sys.argv[1] == 'archive':
        archive(sys.argv[2])
    elif sys.argv[1] == 'memo':
        close()
