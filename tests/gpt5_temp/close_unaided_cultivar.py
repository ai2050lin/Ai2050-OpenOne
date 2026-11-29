from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE,ROOT
from unaided_cultivar_parts import OUT,WHY,read
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work'])
if sys.argv[1]=='archive':
    b=read(w/'browser.json')
    assert b['cultivarChecks']==12 and b['cases']==36 and b['empty'] and not b['errors']
    rc=read(w/'server-receipt.json')
    roles={r['name']:r['role'] for r in rc['artifacts']}
    roles.update(common_roles());roles['view-labels.json']='derived';roles['surface-codes.json']='evidence';roles['affirmative-descriptive.json']='evidence'
    roles.update(dict.fromkeys(['variant-readout.json','acquired-logsumexp-cases.jsonl','acquired-logsumexp-summary.json'],'evidence'))
    roles['readout-correction-plan.json']='reproducibility'
    roles['prefix-integrity.json']='evidence'
    launch=Path(__file__).with_name('run_cultivar_parts.py')
    shutil.copyfile(launch,w/launch.name);roles[launch.name]='reproducibility'
    publish(w,WHY,roles,['unaided_cultivar_parts.py','unaided_cultivar_score.py','unaided_cultivar_review.py','unaided_bilingual_view.html',
        'unaided_bilingual_colour.py','unaided_consistency_norms.py','unaided_cultivar_logit_replay.py',
        'test_unaided_request_pilot.cjs','build_object_colour_index.py'],sys.argv[2])
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
elif sys.argv[1]=='memo':
    for name in {r['name'] for r in read(w/'lookup.json')}:
        out=StringIO()
        with redirect_stdout(out):lookup(name)
        hits=[json.loads(l) for l in out.getvalue().splitlines() if '无档案水果品种和部位的实测颜色回答' in l]
        assert len({r['case'] for r in hits})==6
    finish(w,w,3206,'固定成熟度的果皮与果肉：Qwen 原生品种选色、去物名及同色对照',PAGE)
    print('Checked six archive name lookups, all 36 cases and the GPT5 research memo.')
