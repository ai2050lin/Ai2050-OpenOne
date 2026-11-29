from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from close_sibling_capacity import ROOT,PAGE,common_roles,publish,finish
from crystal_component_cross import OUT,WHY,CELLS,MATERIAL,file_sha,read,lines
from crystal_component_review import ZH,TITLE,folder
from build_object_colour_index import lookup

def archive(token):
    w=folder();browser=read(w/'browser.json')
    assert (browser['checked'],browser['new'],browser['old'])==(66,22,44) and browser['lookup'] and browser['empty'] and browser['missingGate'] and not browser['errors']
    first=read(Path(read(OUT/'work.json')['record'])/'server-receipt.json')
    assert first['readback_verified'] and not first['missing_core_roles']
    roles={a['name']:a['role'] for a in first['artifacts']}|common_roles()|{'old-source.json':'reproducibility','component-adjudication.json':'evidence'}
    for n in ('close_crystal_component.py','run_crystal_component.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    publish(w,WHY,roles,['crystal_component_cross.py','crystal_component_score.py','crystal_component_review.py','crystal_identity_review.py','unaided_bilingual_view.html','unaided_pear_score.py','test_crystal_component_replay.cjs','build_object_colour_index.py',
        'unaided_flame_roles.py','unaided_grape_seed.py','unaided_grape_seed_material.py','unaided_grape_names.py','unaided_pear_margin.py','unaided_pear_alias.py','unaided_crop_flesh.py'],token)
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')

def memo():
    w=folder()
    for k in CELLS:
        for term in (ZH[k],MATERIAL[k]['name'],MATERIAL[k]['formula']):
            buf=StringIO()
            with redirect_stdout(buf):lookup(term)
            hits=[json.loads(x) for x in buf.getvalue().splitlines() if TITLE in x]
            assert len({v['case'] for v in hits})==6 and all(v['model_measured'] and Path(v['replay'].split('#')[0]).is_file() for v in hits)
    finish(w,w,3216,TITLE,PAGE)
    ck=w/'generation-checkpoint.jsonl'
    if ck.exists():
        assert ck.resolve().parent==w.resolve() and w.resolve().is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve())
        assert [(r['case_id'],r['ids'],r['eos']) for r in lines(ck)]==[(r['case_id'],r['generated_ids'],r['eos']) for r in lines(w/'native-answers.jsonl')]
        print('Verified duplicate removed, bytes:',ck.stat().st_size);ck.unlink()
    print('Verified the replay index and the GPT5 research memo.',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    else:memo()
