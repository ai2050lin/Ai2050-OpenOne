from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE,ROOT
from unaided_crop_identity import OUT,WHY,read,lines
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work']).resolve(strict=True)
if sys.argv[1]=='archive':
    b=read(w/'browser.json');assert b['cases']==b['checked']==14 and b['empty'] and b['blankNameHidden'] and not b['errors']
    roles={r['name']:r['role'] for r in read(w/'server-receipt.json')['artifacts']}
    roles.update(common_roles());roles['view-labels.json']='derived';roles['post-source.json']='evidence'
    for name in ('run_crop_identity.py','close_crop_identity.py','check_identity_sources.py'):
        shutil.copyfile(Path(__file__).with_name(name),w/name);roles[name]='reproducibility'
    publish(w,WHY,roles,['unaided_crop_identity.py','unaided_identity_review.py','unaided_bilingual_view.html',
             'test_crop_identity_replay.cjs','build_object_colour_index.py'],sys.argv[2])
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
elif sys.argv[1]=='memo':
    for q in lines(w/'questions.jsonl'):
        output=StringIO()
        with redirect_stdout(output):lookup(q['noun'])
        hits=[json.loads(l) for l in output.getvalue().splitlines() if '无作物提示的品种名辨识' in l]
        assert len(hits)==1 and hits[0]['case']==q['case_id'] and Path(hits[0]['replay'].split('#')[0]).is_file()
    finish(w,w,3209,'品种名能否唤起作物类别以及与先前错色的关系',PAGE)
    checkpoint=w/'generation-checkpoint.jsonl'
    if checkpoint.exists():
        assert checkpoint.resolve().parent==w and w.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve())
        a=lines(w/'native-answers.jsonl');c=lines(checkpoint)
        assert [(z['case_id'],z['ids'],z['eos']) for z in c]==[(z['case_id'],z['generated_ids'],z['eos']) for z in a]
        print('Redundant decode checkpoint verified:',checkpoint.stat().st_size,'bytes');checkpoint.unlink()
    print('Checked all 14 indexed names, full readback hashes and three research journal entries.')
