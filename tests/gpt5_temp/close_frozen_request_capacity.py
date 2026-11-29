"""Verify browser and name lookup evidence, then close the prospective material audit."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import ROOT, common_roles, finish, publish
from frozen_request_capacity import D, TITLE, WHY, read, save
from frozen_request_capacity_review import PAGE


def archive(token):
    browser = read(D/'browser.json')
    assert browser['cases']==623 and len(browser['checked'])==3 and browser['empty'] and not browser['errors']
    assert len(read(D/'lookup.json'))==623
    roles = common_roles() | {
        'families.json':'evidence', 'pairs.json':'evidence', 'freeze.json':'reproducibility',
        'upstream-seal.json':'reproducibility', 'source.json':'reproducibility',
        'new-source-leads.json':'evidence'
    }
    scripts = ['frozen_request_capacity.py','frozen_request_replication_history.py',
               'frozen_request_capacity_view.html','frozen_request_capacity_review.py',
               'test_frozen_request_capacity.cjs','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token)


def register_in_memo():
    from build_object_colour_index import lookup

    evidence = []
    for row in read(D/'view-check.json')['rows']:
        buffer = StringIO()
        with redirect_stdout(buffer):
            lookup(row['source']['name'])
        hits = [json.loads(s) for s in buffer.getvalue().splitlines() if TITLE in s]
        assert len(hits)==1 and hits[0]['case']==row['id'] and hits[0]['model_measured'] is False
        page,anchor = hits[0]['replay'].rsplit('#',1)
        assert Path(page).resolve()==(D/PAGE).resolve() and unquote(anchor)==row['id']
        evidence.append(hits[0])
    save(D/'lookup-check.json',evidence)
    finish(D,D,3270,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='memo':
        register_in_memo()
