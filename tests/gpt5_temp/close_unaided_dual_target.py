"""Finish the registered symmetric target comparison after browser and receipt verification."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_dual_target import OUT,ROOT,WHY,read
from unaided_colour_reference_forms import FORMS
from build_object_colour_index import lookup

if sys.argv[1]=='archive':
    b=read(OUT/'browser.json')
    assert b['cases']==80 and b['dualChecks']==8 and b['empty'] and not b['errors']
    roles=common_roles()
    roles.update(dict.fromkeys(['predictions-before-scoring.json','training-folds.json','disagreements.json','material-index.json'],'evidence'))
    roles['form-design.json']='reproducibility';roles.update(dict.fromkeys(FORMS,'derived'))
    publish(OUT,WHY,roles,['unaided_dual_target.py','unaided_dual_target_score.py','unaided_dual_target_review.py',
        'unaided_colour_reference_forms.py','unaided_bilingual_score.py','unaided_colour_score.py',
        'test_unaided_request_pilot.cjs','build_object_colour_index.py'],sys.argv[2])
elif sys.argv[1]=='memo':
    for name in {r['name'] for r in read(OUT/'lookup.json')}:
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        rows=[json.loads(t) for t in buf.getvalue().splitlines() if '无档案跨运行典型色与实际选色对称复核' in t]
        assert len({r['case'] for r in rows})==4
    finish(OUT,OUT,3204,'同一原场对人类典型色与模型实际选色的对称预测',PAGE)
    print('Verified 20 name lookups, 80 cases, the GPT5 research memo and archived payload digests.')
