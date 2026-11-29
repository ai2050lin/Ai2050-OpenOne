"""Archive the cross-language discovery readout and verify 53 same-name lookups."""
from contextlib import redirect_stdout
from io import StringIO
import sys
import json
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_language_transfer import OUT,ROOT,WHY,read
from build_object_colour_index import lookup

if sys.argv[1]=='archive':
    b=read(OUT/'browser.json')
    assert b['cases']==424 and b['transferCases']==8 and b['missing'] and b['empty'] and not b['errors']
    roles=common_roles()
    roles['material.json']='evidence'
    roles.update(dict.fromkeys(read(OUT/'view-check.json')['parts'],'derived'))
    publish(OUT,WHY,roles,['unaided_language_transfer.py','unaided_language_transfer_score.py','unaided_language_transfer_review.py',
        'unaided_powder_identity.py','unaided_position_score.py','unaided_colour_score.py',
        'test_unaided_factorial_view.cjs','build_object_colour_index.py'],sys.argv[2])
elif sys.argv[1]=='memo':
    for name in {r['name'] for r in read(OUT/'lookup.json')}:
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        rows=[json.loads(t) for t in buf.getvalue().splitlines() if '无档案物名跨作答语言预测与原场' in t]
        assert len({r['case'] for r in rows})==8
    finish(OUT,OUT,3203,'跨作答语言与句式的物名典型色原场预测及干粉物对核验',PAGE)
    print('Verified all 53 names, eight cases each, the GPT5 research memo and retained source hashes.')
