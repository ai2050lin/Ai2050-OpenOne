"""Verify the question-level replay, publish measured fields and round-trip representative names."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys

from close_sibling_capacity import common_roles, finish, PAGE, publish
from unaided_attribute_history import D, WHY
from unaided_colour_memory import ROOT, read


def archive(token):
    browser = read(D/'browser.json')
    number = read(D/'conclusion.json')['prompts']
    assert browser['cases'] == number and len(set(browser['checked'])) == 4
    assert browser['limits'][0] < browser['limits'][1] and browser['empty'] and not browser['errors']
    roles = common_roles() | {'native.json': 'reproducibility', 'pairs.json': 'evidence',
                              'pair-results.json': 'evidence', 'native-answers.jsonl': 'evidence'}
    roles.update({n: 'native_field' for n in read(D/'native.json')['files']})
    scripts = ['unaided_attribute_history.py', 'unaided_attribute_request.py', 'unaided_attribute_score.py',
               'unaided_attribute_review.py', 'unaided_colour_run.py', 'unaided_colour_memory.py',
               'unaided_colour_history.py', 'real_object_color_atlas.py', 'fresh_identity_view.py',
               'fresh_identity_view.html', 'test_unaided_attribute.cjs', 'build_object_colour_index.py']
    publish(D, WHY, roles, scripts, token)


def completed():
    from build_object_colour_index import lookup
    for sample in read(D/'view-check.json')['examples']:
        output = StringIO()
        with redirect_stdout(output):
            lookup(sample['name'])
        hits = [json.loads(line) for line in output.getvalue().splitlines() if '无档案物名与颜色或形状请求' in line]
        assert len({r['case'] for r in hits}) == 4 and any(r['case'] == sample['id'] for r in hits)
        assert all(Path(r['replay'].split('#')[0]).is_file() for r in hits)
    finish(D, D, 3194, '无档案同物名的颜色与形状请求及物对特异的色词变化', PAGE)
    print('Verified noun lookup and the GPT5 research memo.')


if __name__ == '__main__':
    if sys.argv[1] == 'archive':
        archive(sys.argv[2])
    elif sys.argv[1] == 'memo':
        completed()
