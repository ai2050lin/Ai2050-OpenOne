"""Archive the technical pilot, including failed gates and same-case native readouts."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from urllib.parse import unquote

from close_sibling_capacity import common_roles, finish, publish
from object_colour_route_pilot import D, ROOT, TITLE, WHY, file_sha, read, save
from object_colour_route_pilot_replay import PAGE


def archive(token_file):
    b=read(D/'browser.json');v=read(D/'validation.json');r=read(D/'conclusion.json')
    assert b['items']==len(b['checked'])==v['questions']==8 and b['empty'] and not b['errors']
    assert v['native_logits']==8*151936 and v['late_last_position_doses']==1280
    assert v['raw']==file_sha(D/'calibration-fields.npz')
    roles=common_roles()|{'freeze.json':'reproducibility','calibration.json':'evidence',
                         'dose-failures.json':'evidence','calibration-fields.npz':'native_field'}
    if (D/'factorial-checkpoint.json').is_file():roles['factorial-checkpoint.json']='evidence'
    for n in r['files']:roles[n]='native_field'
    frozen=read(D/'freeze.json')['scripts']
    for n in ('tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py'):
        src=ROOT/n
        assert file_sha(src)==frozen[n]
        shutil.copyfile(src,D/src.name);roles[src.name]='reproducibility'
    scripts=['object_colour_route_pilot.py','object_colour_route_pilot_native.py',
             'object_colour_route_pilot_sweep.py','object_colour_route_pilot_replay.py','object_colour_route_dose.py',
             'object_colour_route_readiness.py','full_request_shift_score.py','choice_palette_view.html',
             'test_object_colour_route_replay.cjs','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token_file)


def memo():
    from build_object_colour_index import lookup

    by_name=defaultdict(set)
    for case in read(D/'lookup.json'):by_name[case['name']].add(case['id'])
    verified={}
    for name,ids in by_name.items():
        with redirect_stdout(StringIO()) as out:lookup(name)
        rows=[json.loads(line) for line in out.getvalue().splitlines() if TITLE in line]
        assert {r['case'] for r in rows}==ids and len(rows)==2
        for r in rows:
            f,k=r['replay'].rsplit('#',1)
            assert Path(f).resolve()==(D/PAGE).resolve() and unquote(k)==r['case'] and r['model_measured']
        verified[name]=rows
    save(D/'lookup-check.json',verified)
    finish(D,D,3277,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':memo()
