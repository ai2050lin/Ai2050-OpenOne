"""Finish replay, formal verification, append-only records and checkpoint cleanup."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys

from close_sibling_capacity import common_roles, publish, finish, PAGE, ROOT
from unaided_grape_seed import OUT, WHY, DISCOVERY, RESERVE, read, lines
from build_object_colour_index import lookup

LABEL = '葡萄真名与同种子状态鲜食对照'
w = Path(read(OUT/'work.json')['work']).resolve(strict=True)

def archive(token):
    b = read(w/'browser.json')
    assert b['cases']==87 and b['checked']==85 and b['old']==11 and set(b['reserve'])==set(RESERVE)
    assert b['missing'] and b['empty'] and not b['errors']
    record = Path(read(OUT/'work.json')['record'])
    receipt = read(record/'server-receipt.json')
    roles = {a['name']:a['role'] for a in receipt['artifacts']}
    roles.update(common_roles())
    for name in ('close_grape_seed.py','run_grape_seed.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name)
        roles[name]='reproducibility'
    scripts=['unaided_grape_seed.py','unaided_grape_seed_review.py','unaided_grape_seed_material.py','unaided_grape_seed_score.py',
        'unaided_grape_names.py','unaided_bilingual_view.html','test_grape_seed_replay.cjs','build_object_colour_index.py',
        'unaided_pear_margin.py','unaided_pear_alias.py','unaided_pear_score.py','unaided_crop_flesh.py',
        'unaided_cultivar_parts.py','real_object_color_material.py']
    publish(w,WHY,roles,scripts,token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def check_name(name,n,measured):
    result=StringIO()
    with redirect_stdout(result):lookup(name)
    hits=[json.loads(line) for line in result.getvalue().splitlines() if LABEL in line]
    assert len({h['case'] for h in hits})==n and all(h['model_measured']==measured and Path(h['replay'].split('#')[0]).is_file() for h in hits),name

def memo():
    for m in DISCOVERY.values():
        for name in m['names']:check_name(name,6,True)
    for m in RESERVE.values():
        for name in m['names']:check_name(name,1,False)
    finish(w,w,3213,'无档案葡萄品种名能否超过种子状态和鲜食用途的类别默认',PAGE)
    s=read(w/'conclusion.json')
    checkpoint=w/'generation-checkpoint.jsonl'
    if checkpoint.exists():
        assert w.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve()) and checkpoint.resolve().parent==w
        assert [(x['case_id'],x['ids'],x['eos']) for x in lines(checkpoint)]==[(x['case_id'],x['generated_ids'],x['eos']) for x in lines(w/'native-answers.jsonl')]
        print('Removed verified duplicate checkpoint bytes',checkpoint.stat().st_size)
        checkpoint.unlink()
    print('Verified 14 designation searches and the GPT5 research memo.')

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':memo()
