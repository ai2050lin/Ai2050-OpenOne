"""Publish the incremental physical-source audit and verify lookup and canonical memo."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from club_shirt_independent import OUT,TITLE,WHY,read
from close_sibling_capacity import common_roles,publish,finish
from build_object_colour_index import lookup
from fresh_identity_view import PAGE

if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(OUT/'browser.json')
        assert b['n']==98 and not b['errors'] and len(b['queries'])>=5
        roles=common_roles()
        for name in ('frame.json','sources.json','source-hashes.json','image-sources.json','image-hashes.json',
                     'handbook-images.json','source-register.json','pairs.json'):
            roles[name]='evidence'
        scripts=['club_shirt_independent.py','club_shirt_independent_results.py','club_shirt_exhibits.py',
                 'club_shirt_source_read.py','club_shirt_facts.py','club_home_colour_history.py',
                 'club_shirt_material.py','club_shirt_evaluate.py','fresh_identity_view.py','fresh_identity_view.html',
                 'test_club_shirt_increment.cjs','build_object_colour_index.py']
        publish(OUT,WHY,roles,scripts,sys.argv[2])
    elif sys.argv[1]=='memo':
        for term,expected in [('U.C. Sampdoria','it/Sampdoria'),('Paris SG','fr/Paris Saint-Germain'),('Watford','en/Watford FC')]:
            stream=StringIO()
            with redirect_stdout(stream):lookup(term)
            found=[json.loads(s) for s in stream.getvalue().splitlines() if TITLE in s]
            assert len(found)==1 and found[0]['case']==expected and found[0]['model_measured'] is False
            assert Path(found[0]['replay'].split('#')[0]).is_file()
        finish(OUT,OUT,3243,TITLE,PAGE)
        print('Positive, partial and parent-only aliases verified; one GPT5 MEMO entry.')
