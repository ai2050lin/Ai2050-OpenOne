"""Archive the human comparison and verify both language name lookups."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from german_english_colour_reference import D, TITLE, WHY, read, save
from german_english_colour_review import PAGE


def archive(token):
    browser=read(D/'browser.json')
    assert browser['cases']==180 and len(browser['checked'])==3 and browser['empty'] and not browser['errors']
    assert len(read(D/'lookup.json'))==180
    roles=common_roles()|{
        'identity-join.jsonl':'evidence','identity-seal.json':'reproducibility','freeze.json':'reproducibility',
        'verified-workbook.json':'evidence','next-reference.json':'evidence',
    }
    scripts=['german_english_colour_reference.py','german_english_colour_review.py',
             'frozen_request_capacity.py','published_name_colour_capacity.py','frozen_request_replication_history.py',
             'frozen_request_capacity_view.html','test_frozen_request_capacity.cjs','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token)


def close():
    from build_object_colour_index import lookup

    matched=[]
    for row in read(D/'view-check.json')['rows']:
        for alias in (row['source']['name'],row['source']['de'].strip()):
            buf=StringIO()
            with redirect_stdout(buf):
                lookup(alias)
            found=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
            assert len(found)==1 and found[0]['case']==row['id'] and found[0]['model_measured'] is False
            page,anchor=found[0]['replay'].rsplit('#',1)
            assert Path(page).resolve()==(D/PAGE).resolve() and unquote(anchor)==row['id']
            matched.append(dict(alias=alias,reference=found[0]))
    save(D/'lookup-check.json',matched)
    finish(D,D,3272,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='memo':
        close()
