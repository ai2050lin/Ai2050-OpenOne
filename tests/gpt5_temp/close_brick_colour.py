"""Upload the small primary-source pilot and verify identifiers in the object index."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import ROOT,common_roles,finish,publish,PAGE
from brick_colour_sources import D,WHY,read

def archive(token):
    assert read(D/'browser.json')['cases']==9 and len(read(D/'browser.json')['elements'])==6
    roles=common_roles()|{'source-snapshot.json':'reproducibility','manufacturer.json':'evidence','manufacturer-cards.json':'evidence'}
    roles.update({n:'evidence' for n in read(D/'validation.json')['licensed_files']})
    publish(D,WHY,roles,['brick_colour_sources.py','brick_colour_fetch.py','brick_colour_manufacturer.py','brick_colour_evidence.py',
                         'within_class_colour.py','fresh_identity_view.py','fresh_identity_view.html',
                         'test_brick_colour_catalogue.cjs','build_object_colour_index.py'],token)

def complete():
    from build_object_colour_index import lookup
    for key,expected in [('300121','3001'),('300123','3001'),('s/3001s02','s/3001s02')]:
        buf=StringIO()
        with redirect_stdout(buf):lookup(key)
        hits=[json.loads(x) for x in buf.getvalue().splitlines() if '积木设计、元素号与目录配色' in x]
        assert len(hits)==1 and hits[0]['case']==expected
    finish(D,D,3192,'同一零件设计的红蓝元素与两份目录名称的可辨识性',PAGE)
    print('Verified element and subpart lookup and two memo entries.')

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
