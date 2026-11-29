from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from memory_colours_novelty import OUT,ROOT,WHY,read

def archive(token):
    check=read(OUT/'browser.json')
    assert check['cases']==109 and set(check['checked'])=={'same','excluded','pending'} and not check['errors']
    roles=common_roles()|{'source.json':'evidence','publisher.pdf':'evidence','来源与许可.md':'reproducibility'}
    publish(OUT,WHY,roles,['memory_colours_novelty.py','memory_colours_novelty_measure.py','memory_colours_novelty_review.py',
        'test_memory_colours_novelty.cjs','fresh_identity_view.py','fresh_identity_view.html','build_object_colour_index.py'],token)

def complete():
    from build_object_colour_index import lookup
    for v in read(OUT/'view-check.json')['checks'].values():
        out=StringIO()
        with redirect_stdout(out):lookup(v['name'])
        hits=[json.loads(l) for l in out.getvalue().splitlines() if '人类典型色与已测物名的重合' in l]
        assert any(h['case']==v['id'] for h in hits)
    finish(OUT,OUT,3197,'独立物名确认的材料门，Memory Colors 与旧调查的重合及上界',PAGE)
    print('Checked source rows, search, provenance, memos.')

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
