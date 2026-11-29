from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE,ROOT
from unaided_grape_names import OUT,WHY,NAMES,read,lines
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work']).resolve(strict=True)
if sys.argv[1]=='archive':
    check=read(w/'browser.json');assert check['cases']==check['checked']==19 and check['missing'] and check['empty'] and not check['errors']
    roles={a['name']:a['role'] for a in read(w/'server-receipt.json')['artifacts']}
    roles.update(common_roles())
    for name in ('close_grape_names.py','run_grape_names.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name);roles[name]='reproducibility'
    publish(w,WHY,roles,['unaided_grape_names.py','unaided_grape_review.py','unaided_bilingual_view.html','test_grape_names_replay.cjs','build_object_colour_index.py',
                         'unaided_pear_margin.py','unaided_pear_alias.py','unaided_pear_score.py','unaided_crop_flesh.py','unaided_cultivar_parts.py','real_object_color_material.py'],sys.argv[2])
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
elif sys.argv[1]=='memo':
    for _,name,_,_,_ in NAMES:
        result=StringIO()
        with redirect_stdout(result):lookup(name)
        hits=[json.loads(line) for line in result.getvalue().splitlines() if '葡萄双真名、作物与鲜果外皮' in line]
        assert len({h['case'] for h in hits})==4 and all(Path(h['replay'].split('#')[0]).is_file() for h in hits)
    finish(w,w,3212,'葡萄的两个真实品种名与鲜果表皮能否同时超过类别提示',PAGE)
    checkpoint=w/'generation-checkpoint.jsonl'
    if checkpoint.exists():
        assert w.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve()) and checkpoint.resolve().parent==w
        assert [(x['case_id'],x['ids'],x['eos']) for x in lines(checkpoint)]==[(x['case_id'],x['generated_ids'],x['eos']) for x in lines(w/'native-answers.jsonl')]
        print('Removed verified duplicate checkpoint bytes',checkpoint.stat().st_size);checkpoint.unlink()
    print('Verified four cultivar-name searches and three journal appends.')
