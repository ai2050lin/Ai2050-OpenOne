from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys

from close_sibling_capacity import common_roles,publish,finish,PAGE,ROOT
from unaided_native_layout import OUT,WHY,read
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work'])
if sys.argv[1]=='archive':
    b=read(w/'browser.json')
    assert b['cases']==104 and b['cultivarChecks']==13 and b['empty'] and not b['errors']
    roles={r['name']:r['role'] for r in read(w/'server-receipt.json')['artifacts']}
    roles.update(common_roles());roles['view-labels.json']='derived';roles['name-offset-errors.json']='evidence'
    for name in ('run_unaided_layout.py','close_unaided_layout.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name);roles[name]='reproducibility'
    publish(w,WHY,roles,['unaided_native_layout.py','unaided_layout_review.py','unaided_bilingual_view.html',
            'unaided_cultivar_review.py','test_unaided_request_pilot.cjs','build_object_colour_index.py'],sys.argv[2])
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
elif sys.argv[1]=='memo':
    for name in ('Hayward kiwifruit','Hort16A kiwifruit'):
        output=StringIO()
        with redirect_stdout(output):lookup(name)
        hits=[json.loads(l) for l in output.getvalue().splitlines() if '无档案同输入的填充与批次行校准' in l]
        assert len(set(h['case'] for h in hits))==52 and all(Path(h['replay'].split('#')[0]).exists() for h in hits)
    finish(w,w,3207,'排除计算位置干扰后，两种猕猴桃的绿黄偏好仍有差异',PAGE)
    print('Verified 104 indexed native layouts and appended the GPT5 research memo.',flush=True)
