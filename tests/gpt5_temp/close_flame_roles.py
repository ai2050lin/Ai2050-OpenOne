"""Publish and read back the measured role/position experiment and finish its journals."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import ROOT, PAGE, common_roles, publish, finish
from unaided_flame_roles import OUT, WHY, NAMES, read, lines
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work']).resolve(strict=True)
LABEL='葡萄品种名与运输批次字段的无档案选色'
def archive(token):
    b=read(w/'browser.json')
    assert b['cases']==b['checked']==124 and b['old']==20 and b['missing'] and b['empty'] and not b['errors']
    receipt=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    roles={a['name']:a['role'] for a in receipt['artifacts']}|common_roles()
    for name in ('close_flame_roles.py','run_flame_roles.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name);roles[name]='reproducibility'
    scripts=['unaided_flame_roles.py','unaided_flame_roles_score.py','unaided_flame_roles_review.py',
             'unaided_grape_seed.py','unaided_grape_seed_material.py','unaided_grape_names.py','unaided_pear_margin.py',
             'unaided_pear_score.py','unaided_pear_alias.py','unaided_crop_flesh.py','unaided_bilingual_view.html',
             'test_flame_roles_replay.cjs','build_object_colour_index.py']
    publish(w,WHY,roles,scripts,token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def finish_local():
    for key,name in NAMES.items():
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        hits=[json.loads(s) for s in buf.getvalue().splitlines() if LABEL in s]
        assert len(set(z['case'] for z in hits))==(28 if key in ('flame','orbit') else 12)
        assert all(z['model_measured'] and Path(z['replay'].split('#')[0]).is_file() for z in hits)
    finish(w,w,3214,'同一葡萄名写在品种栏或运输批次栏时如何改变选色',PAGE)
    checkpoint=w/'generation-checkpoint.jsonl'
    if checkpoint.exists():
        assert w.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve()) and checkpoint.resolve().parent==w
        assert [(r['case_id'],r['ids'],r['eos']) for r in lines(checkpoint)]==[(r['case_id'],r['generated_ids'],r['eos']) for r in lines(w/'native-answers.jsonl')]
        print('Removing verified duplicate',checkpoint,checkpoint.stat().st_size,flush=True);checkpoint.unlink()
    print('Verified eight name lookups, three research journals and cleanup.',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':finish_local()
