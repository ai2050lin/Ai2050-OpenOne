from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_bilingual_colour import OUT,ROOT,read,WHY

w=Path(read(OUT/'work.json')['work'])
if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(w/'browser.json');assert b['checked']==8 and b['cases']==80 and not b['errors']
        base=read(w/'server-receipt.json');roles={a['name']:a['role'] for a in base['artifacts']}
        roles.update(common_roles());roles['wordnet-license.txt']='reproducibility'
        publish(w,WHY,roles,['unaided_bilingual_colour.py','unaided_bilingual_review.py','unaided_bilingual_score.py',
            'unaided_colour_aliases.py','unaided_bilingual_view.html','test_unaided_request_pilot.cjs','build_object_colour_index.py'],sys.argv[2])
        shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
    elif sys.argv[1]=='memo':
        from build_object_colour_index import lookup
        for noun in {r['name'] for r in read(w/'lookup.json')}:
            buf=StringIO()
            with redirect_stdout(buf):lookup(noun)
            matches=[json.loads(line) for line in buf.getvalue().splitlines() if '无档案英汉回答语言与颜色内容' in line]
            assert len({r['case'] for r in matches})==4
        finish(w,w,3200,'无档案物名只改中英文答词语言，以及新物对的词义核验',PAGE)
        print('Verified all 20 lookups and appended the GPT5 research memo.')
