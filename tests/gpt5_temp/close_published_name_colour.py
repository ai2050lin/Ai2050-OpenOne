"""Archive, read back and index the English published norm comparison."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from published_name_colour_capacity import D, TITLE, WHY, read, save
from published_name_colour_review import PAGE


def archive(token):
    browser = read(D/'browser.json')
    assert browser['cases']==12 and len(browser['checked'])==3 and browser['empty'] and not browser['errors']
    assert len(read(D/'lookup.json'))==12
    roles=common_roles() | {
        'pairs.json':'evidence','supplement-review.json':'evidence','plural-crosscheck.json':'evidence','freeze.json':'reproducibility'
    }
    scripts=['published_name_colour_capacity.py','published_name_colour_review.py','frozen_request_capacity.py',
             'frozen_request_capacity_view.html','frozen_request_replication_history.py',
             'test_frozen_request_capacity.cjs','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token)


def close():
    from build_object_colour_index import lookup
    result = []
    for expected in read(D/'view-check.json')['rows']:
        buffer = StringIO()
        with redirect_stdout(buffer):
            lookup(expected['source']['name'])
        matches = [json.loads(s) for s in buffer.getvalue().splitlines() if TITLE in s]
        assert len(matches)==1 and matches[0]['case']==expected['id'] and matches[0]['model_measured'] is False
        page,anchor = matches[0]['replay'].rsplit('#',1)
        assert Path(page).resolve()==(D/PAGE).resolve() and unquote(anchor)==expected['id']
        result.append(matches[0])
    save(D/'lookup-check.json',result)
    image = D/'tmp/supplement-1.png'
    freed = 0
    if image.is_file():
        assert image.resolve().parent == (D/'tmp').resolve() and image.resolve().is_relative_to(D.resolve())
        freed = image.stat().st_size
        image.unlink()
    save(D/'cleanup.json',dict(removed_preview_bytes=freed,retained_public_pdf='EuropePMC-Presentation1.pdf'))
    finish(D,D,3271,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='memo':
        close()
