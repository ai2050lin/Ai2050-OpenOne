from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE,ROOT
from unaided_crop_flesh import OUT,WHY,read,lines
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work']).resolve(strict=True)
if sys.argv[1]=='archive':
    b=read(w/'browser.json');assert b['cases']==20 and b['cultivarChecks']==12 and b['empty'] and not b['errors']
    roles={r['name']:r['role'] for r in read(w/'server-receipt.json')['artifacts']}
    roles.update(common_roles());roles['view-labels.json']='derived'
    for name in ('run_unaided_crop.py','close_unaided_crop.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name);roles[name]='reproducibility'
    publish(w,WHY,roles,['unaided_crop_flesh.py','unaided_crop_review.py','unaided_bilingual_view.html',
             'test_unaided_request_pilot.cjs','build_object_colour_index.py'],sys.argv[2])
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
elif sys.argv[1]=='memo':
    for q in lines(w/'questions.jsonl'):
        output=StringIO()
        with redirect_stdout(output):lookup(q['case_id'])
        hits=[json.loads(l) for l in output.getvalue().splitlines() if '无档案薯类品种和等长名称对照' in l]
        assert len(hits)==1 and Path(hits[0]['replay'].split('#')[0]).is_file()
    finish(w,w,3208,'具名薯类的生鲜切面颜色、去品种与等长替代名的自由答色',PAGE)
    checkpoint=w/'generation-checkpoint.jsonl'
    if checkpoint.exists():
        assert checkpoint.resolve().parent==w and w.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve())
        a=lines(w/'native-answers.jsonl');c=lines(checkpoint)
        assert [(z['case_id'],z['ids'],z['eos']) for z in c]==[(z['case_id'],z['generated_ids'],z['eos']) for z in a]
        print('Removed redundant, byte-accounted decode checkpoint after readback:',checkpoint.stat().st_size,'bytes')
        checkpoint.unlink()
    print('Verified all 20 replay index keys and the GPT5 research memo.')
