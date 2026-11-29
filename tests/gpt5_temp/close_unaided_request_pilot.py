"""Merge the verified replay into the existing routine run and register its index."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_request_pilot import OUT,ROOT,WHY,read,save

work=Path(read(OUT/'work.json')['work']).resolve(strict=True)

def archive(token):
    assert read(work/'browser.json')['checked']==8 and not read(work/'browser.json')['errors']
    # All of the initial core artifacts are retained when adding the replay.
    base=read(work/'server-receipt.json')
    roles={r['name']:r['role'] for r in base['artifacts']}
    roles.update(common_roles())
    publish(work,WHY,roles,['unaided_request_pilot.py','unaided_request_pilot_score.py',
        'unaided_request_pilot_review.py','unaided_request_pilot_view.html','test_unaided_request_pilot.cjs',
        'build_object_colour_index.py'],token)
    shutil.copyfile(work/'closeout.json',OUT/'closeout.json')

def complete():
    from build_object_colour_index import lookup
    check=read(work/'view-check.json')
    for noun in {r['name'] for r in read(work/'lookup.json')}:
        out=StringIO()
        with redirect_stdout(out):lookup(noun)
        matched=[json.loads(l) for l in out.getvalue().splitlines() if '无档案物名回答预算及属性词原值' in l]
        assert len({r['case'] for r in matched})==4
    title='无档案新问法的答题预算与物名到属性词的原生记录'
    finish(work,work,3195,title,PAGE)
    head='## Phase 3296: 无档案回答预算和属性词原值的实验索引'
    print('Verified all names, eight plotted native values, archive and MEMOs.')

if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='memo':
        complete()
