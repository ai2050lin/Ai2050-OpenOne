"""Publish the closed source-capacity audit and verify object-name indexing."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from bean_seedcoat_material import OUT,WHY,TITLE,read
from close_sibling_capacity import common_roles,publish,finish
from fresh_identity_view import PAGE
from build_object_colour_index import lookup

if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(OUT/'browser.json')
        assert b['cases']==298 and len(b['queries'])==6 and not b['errors']
        assert read(OUT/'independent-check.json')['independent_parser_matches']==299
        roles=common_roles()|{n:'evidence' for n in ['frame.json','resume.json','source.json','policy.json','sources.json','source-checks.json','name-review.json','class-check.json','independent-check.json','next-history.json']}
        scripts=['bean_seedcoat_material.py','bean_seedcoat_roster.py','bean_seedcoat_sources.py','bean_seedcoat_audit.py','bean_seedcoat_review.py','club_shirt_catalogue.py','club_shirt_catalogue_access.py','club_shirt_independent.py','club_shirt_material.py','club_home_colour_history.py','fresh_identity_view.py','fresh_identity_view.html','build_object_colour_index.py','test_bean_seedcoat.cjs']
        publish(OUT,WHY,roles,scripts,sys.argv[2])
    elif sys.argv[1]=='memo':
        for term,expected in [('Lakeland','bean/agrii'),('2W-33-2','bean/arroyoloro'),('Violeta','bean/violeta')]:
            output=StringIO()
            with redirect_stdout(output):lookup(term)
            hits=[json.loads(s) for s in output.getvalue().splitlines() if TITLE in s]
            assert len(hits)==1 and hits[0]['case']==expected and hits[0]['model_measured'] is False
            assert Path(hits[0]['replay'].split('#')[0]).is_file()
        finish(OUT,OUT,3245,TITLE,PAGE)
        print('Verified research-index lookups and canonical memo.',flush=True)
