"""Publish the archived-value feasibility result and verify original-question lookup."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import sys

from close_sibling_capacity import common_roles, finish, publish
from object_colour_route_reflect import D, TITLE, WHY, file_sha, read, save
from object_colour_route_reflect_replay import PAGE


def archive(token_file):
    v=read(D/'validation.json');b=read(D/'browser.json')
    assert v['questions']==b['items']==len(b['checked'])==8 and b['empty'] and not b['errors']
    assert v['sites']==644 and v['equal_absolute_coordinates']==644*5120
    assert v['vectors']==file_sha(D/'reflected-endpoints.npz')
    roles=common_roles()|{'freeze.json':'reproducibility','sites.jsonl':'evidence',
        'fallback-diagnostics.json':'evidence','reflected-endpoints.npz':'evidence'}
    scripts=['object_colour_route_reflect.py','object_colour_route_reflect_math.py','object_colour_route_reflect_replay.py',
        'object_colour_route_dose.py','object_colour_route_attain.py','object_colour_route_readiness.py',
        'object_colour_route_attain_proof.py','choice_palette_view.html','test_object_colour_route_replay.cjs',
        'build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token_file)


def memo():
    from build_object_colour_index import lookup

    names=defaultdict(set)
    for q in read(D/'lookup.json'):names[q['name']].add(q['id'])
    verified={}
    for name,ids in names.items():
        with redirect_stdout(StringIO()) as f:lookup(name)
        rows=[json.loads(s) for s in f.getvalue().splitlines() if TITLE in s]
        assert {row['case'] for row in rows}==ids
        for row in rows:
            page,key=row['replay'].rsplit('#',1)
            assert Path(page).resolve()==(D/PAGE).resolve() and unquote(key)==row['case'] and row['model_measured']
        verified[name]=rows
    save(D/'lookup-check.json',verified)
    finish(D,D,3279,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':memo()
