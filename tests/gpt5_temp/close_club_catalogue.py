"""Publish the feasibility decision and verify title-specific name lookups."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from club_shirt_catalogue import OUT, WHY, TITLE, read
from close_sibling_capacity import common_roles, publish, finish
from fresh_identity_view import PAGE
from build_object_colour_index import lookup

if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(OUT/'browser.json')
        assert b['n']==98 and len(b['queries'])==5 and not b['errors']
        roles=common_roles()|{n:'evidence' for n in ['pairs.json','frame.json','access-policy.json','next-family-lookup.json']}
        scripts=['club_shirt_catalogue.py','club_shirt_catalogue_access.py','club_shirt_catalogue_results.py','club_shirt_independent.py','club_shirt_material.py','club_home_colour_history.py','fresh_identity_view.py','fresh_identity_view.html','build_object_colour_index.py','test_club_catalogue.cjs']
        publish(OUT,WHY,roles,scripts,sys.argv[2])
    elif sys.argv[1]=='memo':
        for term,ident in [('Fiorentina','it/ACF Fiorentina'),('U.C. Sampdoria','it/Sampdoria'),('Watford','en/Watford FC')]:
            stream=StringIO()
            with redirect_stdout(stream):lookup(term)
            hits=[json.loads(line) for line in stream.getvalue().splitlines() if TITLE in line]
            assert len(hits)==1 and hits[0]['case']==ident and hits[0]['model_measured'] is False
            assert Path(hits[0]['replay'].split('#')[0]).is_file()
        finish(OUT,OUT,3244,TITLE,PAGE)
        print('Archived object aliases and single memo checked.')
