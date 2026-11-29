"""Archive verified aggregates and exercise both 3D modes by object name."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from choice_palette_triangulation import D, TITLE, WHY, read, save
from choice_palette_review import PAGE


def archive(token):
    browser=read(D/'browser.json')
    assert browser['items']==143 and len(browser['checked'])==3 and browser['empty'] and not browser['errors']
    assert read(D/'workbook-counts-check.json')['matched']
    assert len(read(D/'lookup.json'))==143
    roles=common_roles()|{
        'english-source-preview.json':'reproducibility','identity-join.jsonl':'evidence',
        'identity-seal.json':'reproducibility','freeze.json':'reproducibility',
        'source-alignment-amendment.json':'reproducibility','workbook-counts-check.json':'evidence',
        'source-discrepancies.json':'evidence','unjoined-german.jsonl':'evidence',
    }
    scripts=['choice_palette_triangulation.py','choice_palette_source_alignment.py','choice_palette_review.py',
             'choice_palette_view.html','test_choice_palette_replay.cjs','keha_choice_source_history.py',
             'german_english_colour_reference.py','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token)


def close():
    from build_object_colour_index import lookup

    unique={}
    for row in read(D/'view-check.json')['items']:
        for alias in set((row['source']['name'],row['alias'])):
            buffer=StringIO()
            with redirect_stdout(buffer):
                lookup(alias)
            found=[json.loads(line) for line in buffer.getvalue().splitlines() if TITLE in line]
            assert len(found)==1 and found[0]['case']==row['id'] and found[0]['model_measured'] is False
            page,anchor=found[0]['replay'].rsplit('#',1)
            assert Path(page).resolve()==(D/PAGE).resolve() and unquote(anchor)==row['id']
            unique[alias]=found[0]
    save(D/'lookup-check.json',unique)
    finish(D,D,3273,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='memo':
        close()
