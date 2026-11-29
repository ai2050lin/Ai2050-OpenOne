"""Publish the discovery scorer and verify the same names reach both scores and native data."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_colour_answer_audit import OUT,ROOT,WHY,read
from unaided_colour_answer_view import NATIVE

def archive(token):
    b=read(OUT/'browser.json')
    assert b['checked']==8 and b['cases']==80 and not b['errors']
    roles=common_roles()|{NATIVE:'derived','masked.json':'evidence','masked-reading.tsv':'evidence'}
    publish(OUT,WHY,roles,['unaided_colour_answer_audit.py','unaided_colour_answer_report.py','unaided_colour_answer_parser.py',
        'unaided_colour_answer_view.py','unaided_colour_answer_view.html','test_unaided_answer_parser.py','test_unaided_answer_view.cjs','build_object_colour_index.py'],token)

def finish_run():
    from build_object_colour_index import lookup
    for n in {v['name'] for v in read(OUT/'lookup.json')}:
        buf=StringIO()
        with redirect_stdout(buf):lookup(n)
        matches=[json.loads(v) for v in buf.getvalue().splitlines() if '无档案原答颜色含义与格式复核' in v]
        assert len({m['case'] for m in matches})==4
    finish(OUT,OUT,3196,'无档案典型色答词的遮蔽复读、语义与标点分账',PAGE)
    head='## Phase 3297: 无档案颜色回答的离线评分索引'
    print('Confirmed all object lookups and the GPT5 research memo.')

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':finish_run()
