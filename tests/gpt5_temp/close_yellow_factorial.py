from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import sys
import json
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_yellow_factorial import OUT,ROOT,read,WHY

w=Path(read(OUT/'work.json')['work'])
if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(w/'browser.json');v=read(w/'view-check.json')
        assert b['checked']==8 and b['cases']==v['n'] and b['parts']==len(v['parts']) and b['missing'] and not b['errors']
        base=read(w/'server-receipt.json');roles={a['name']:a['role'] for a in base['artifacts']}
        roles.update(common_roles());roles.update(dict.fromkeys(v['parts'],'derived'))
        publish(w,WHY,roles,['unaided_yellow_factorial.py','unaided_yellow_score.py','unaided_yellow_review.py',
            'unaided_factorial_view.html','test_unaided_factorial_view.cjs','build_object_colour_index.py','unaided_bilingual_colour.py'],sys.argv[2])
        shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
    elif sys.argv[1]=='memo':
        from build_object_colour_index import lookup
        for n in {r['name'] for r in read(w/'lookup.json')}:
            buf=StringIO()
            with redirect_stdout(buf):lookup(n)
            matches=[json.loads(line) for line in buf.getvalue().splitlines() if '无档案问答语言正交与黄色偏选' in line]
            assert len({r['case'] for r in matches})==8
        finish(w,w,3201,'无档案物体典型色，提问语言与回答语言对黄色误报的正交检验',PAGE)
        print('Verified every name, eight answers per name and the GPT5 research memo.')
