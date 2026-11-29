"""Publish, read back, and index the cross-frame original-position experiment."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import common_roles, publish, finish, PAGE
from unaided_position_transfer import OUT,ROOT,WHY,read
from unaided_position_report import NATIVE

if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(OUT/'browser.json');assert b['cases']==80 and b['checked']==8 and not b['errors']
        publish(OUT,WHY,common_roles()|{NATIVE:'derived','linear-operators.npz':'evidence'},
                ['unaided_position_transfer.py','unaided_position_score.py','unaided_position_report.py',
                 'unaided_position_view.html','test_unaided_position_view.cjs','build_object_colour_index.py',
                 'unaided_colour_answer_audit.py','unaided_colour_score.py','unaided_request_pilot.py'],sys.argv[2])
    elif sys.argv[1]=='memo':
        from build_object_colour_index import lookup
        for name in {v['name'] for v in read(OUT/'lookup.json')}:
            buf=StringIO()
            with redirect_stdout(buf):lookup(name)
            found=[json.loads(line) for line in buf.getvalue().splitlines() if '无档案提问前后四位置典型色预测' in line]
            assert len({r['case'] for r in found})==4
        finish(OUT,OUT,3198,'无档案物名的典型色在提问前后四位置的跨句式读出',PAGE)
        print('Verified all object lookups; appended the GPT5 research memo.')
