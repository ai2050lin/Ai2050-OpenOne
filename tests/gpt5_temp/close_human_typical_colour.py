"""Read the complete server package back before indexing the human reference audit."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from human_typical_colour import OUT,WHY,ROOT,read
from human_typical_colour_review import NATIVE

if __name__=='__main__':
    if sys.argv[1]=='archive':
        b=read(OUT/'browser.json');assert b['coordinates']==12 and b['names']==198 and not b['errors']
        roles=common_roles()|{NATIVE:'derived','sources.json':'reproducibility'}
        publish(OUT,WHY,roles,['human_typical_colour.py','human_typical_colour_review.py','human_typical_colour_view.html',
            'test_human_typical_colour.cjs','build_object_colour_index.py','memory_colours_novelty.py','within_class_colour.py'],sys.argv[2])
    elif sys.argv[1]=='memo':
        from build_object_colour_index import lookup
        for name in ('bee','football','fork','neil'):
            buf=StringIO()
            with redirect_stdout(buf):lookup(name)
            matches=[json.loads(line) for line in buf.getvalue().splitlines() if '人类典型色与无档案原题复核' in line]
            assert len(matches)==1 and matches[0]['case']==name
        finish(OUT,OUT,3199,'三份人类典型色判断与无档案原答、提问前预测复核',PAGE)
        for filename in ('tanaka-inspect.png','nagai-inspect.png'):
            f=OUT/filename
            if f.exists() and f.resolve().parent==OUT.resolve():f.unlink()
        print('Verified receipts and both measured and unmeasured lookups; indexed the GPT5 research memo.')
