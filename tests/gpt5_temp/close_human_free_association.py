"""Close the material gate and check the archive lookup from the original model questions."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from human_free_association_colour import D, TITLE, WHY, read, save
from human_association_coverage_view import PAGE


def archive(token):
    browser=read(D/'browser.json')
    assert browser['cases']==88 and len(browser['checked'])==3 and browser['empty'] and not browser['errors']
    assert read(D/'conclusion.json')['gpu_forwards']==0 and not read(D/'coverage.json')['gate']
    assert len(read(D/'lookup.json'))==88
    roles=common_roles()|{
        'material-summaries.json':'evidence','coverage.json':'evidence','source-audit.json':'evidence',
        'freeze.json':'reproducibility',
    }
    scripts=['human_free_association_colour.py','human_association_source_review.py',
             'human_association_coverage_view.py','frozen_request_capacity_view.html',
             'test_frozen_request_capacity.cjs','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token)


def close():
    from build_object_colour_index import lookup

    matches=[]
    for row in read(D/'view-check.json')['rows']:
        buf=StringIO()
        with redirect_stdout(buf):
            lookup(row['source']['name'])
        result=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
        found=next((r for r in result if r['case']==row['id']),None)
        assert len(result)>=2 and found and found['model_measured'] is False
        page,anchor=found['replay'].rsplit('#',1)
        assert Path(page).resolve()==(D/PAGE).resolve() and unquote(anchor)==row['id']
        matches.append(found)
    save(D/'lookup-check.json',matches)
    finish(D,D,3274,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='memo':
        close()
