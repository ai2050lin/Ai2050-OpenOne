"""Archive the four intermediate-query BF16 endpoints, proofs, and original-question replay."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import unquote
import json
import shutil
import sys

from close_sibling_capacity import common_roles, finish, publish
from object_colour_route_attain import D, ROOT, TITLE, WHY, file_sha, read, save
from object_colour_route_attain_replay import PAGE


def archive(token):
    b=read(D/'browser.json');v=read(D/'validation.json');r=read(D/'conclusion.json')
    assert b['items']==v['rows']==r['matched_vocab']==8 and len(b['checked'])==r['sites']==4 and b['empty'] and not b['errors']
    assert v['native_fields']==file_sha(D/'site-fields.npz')
    roles=common_roles()|{'freeze.json':'reproducibility','capture.json':'evidence',
        'scale-proofs.json':'evidence','site-fields.npz':'native_field'}
    frozen=read(D/'freeze.json')['code']
    for n in ('tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py'):
        src=ROOT/n
        assert file_sha(src)==frozen[n]
        shutil.copyfile(src,D/src.name);roles[src.name]='reproducibility'
    scripts=['object_colour_route_attain.py','object_colour_route_attain_native.py','object_colour_route_attain_proof.py',
        'object_colour_route_attain_replay.py','object_colour_route_pilot_native.py','object_colour_route_pilot_sweep.py',
        'object_colour_route_pilot.py','object_colour_route_readiness.py','object_colour_route_dose.py','colon_attain_solver.py',
        'choice_palette_view.html','test_object_colour_route_replay.cjs','build_object_colour_index.py']
    publish(D,WHY,roles,scripts,token)


def memo():
    from build_object_colour_index import lookup

    names=defaultdict(set)
    for q in read(D/'lookup.json'):names[q['name']].add(q['id'])
    checked={}
    for name,ids in names.items():
        with redirect_stdout(StringIO()) as f:lookup(name)
        out=[json.loads(line) for line in f.getvalue().splitlines() if TITLE in line]
        assert {x['case'] for x in out}==ids and len(out)==2
        for row in out:
            target,key=row['replay'].rsplit('#',1)
            assert Path(target).resolve()==(D/PAGE).resolve() and unquote(key)==row['case'] and row['model_measured']
        checked[name]=out
    save(D/'lookup-check.json',checked)
    finish(D,D,3278,TITLE,PAGE)


if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':memo()
