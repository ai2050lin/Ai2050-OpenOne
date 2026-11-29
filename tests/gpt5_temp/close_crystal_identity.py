from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import ROOT,PAGE,common_roles,publish,finish
from crystal_identity import BASE,stage_dir,work,GROUPS,read,save,lines,file_sha
from crystal_identity_review import ids
from build_object_colour_index import lookup

def archive(stage,token):
    w=work(stage);out=stage_dir(stage);b=read(w/'browser.json');s=read(w/'conclusion.json')
    assert b['checked']==s['all'] and b['old']==s['all']-s['new'] and b['cases']==s['all']+b['missing'] and b['empty'] and not b['errors']
    first=read(Path(read(out/'work.json')['record'])/'server-receipt.json')
    roles={a['name']:a['role'] for a in first['artifacts']}|common_roles()
    for n in ('close_crystal_identity.py','run_crystal_identity.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    if stage=='transfer':
        src=work('discovery');receipt=read(Path(read(stage_dir('discovery')/'work.json')['record'])/'server-receipt.json')
        needed={r['file'] for r in lines(w/'case_results.jsonl') if r['source']}|{'questions.jsonl','native-answers.jsonl','native.json','conclusion.json'}
        hashes={v['name']:v['sha256'] for v in receipt['artifacts']}
        assert all(file_sha(src/n)==hashes[n] for n in needed)
        save(w/'old-native-source.json',dict(run=read(src/'registration.json')['id'],receipt=receipt['receipt_sha256'],files={n:hashes[n] for n in sorted(needed)}))
        roles['old-native-source.json']='reproducibility'
    publish(w,read(out/'material.json')['why'],roles,['crystal_identity.py','crystal_identity_material.py','crystal_identity_score.py','crystal_identity_review.py',
        'unaided_flame_roles.py','unaided_grape_seed.py','unaided_grape_seed_material.py','unaided_grape_names.py','unaided_pear_margin.py','unaided_pear_score.py',
        'unaided_pear_alias.py','unaided_crop_flesh.py','unaided_bilingual_view.html','test_crystal_identity_replay.cjs','build_object_colour_index.py'],token)
    shutil.copyfile(w/'closeout.json',out/'closeout.json')

def memo(stage):
    w=work(stage);out=stage_dir(stage);discovery=stage=='discovery';label='晶体名称与化学式的无档案发现' if discovery else '预留碘化物的无档案迁移'
    for k in GROUPS[stage]+(GROUPS['transfer'] if discovery else []):
        measured=k in GROUPS[stage]
        for v in ids(k)[:3]:
            buf=StringIO()
            with redirect_stdout(buf):lookup(v)
            hits=[json.loads(x) for x in buf.getvalue().splitlines() if label in x]
            assert len(set(z['case'] for z in hits))==(6 if measured else 1) and all(z['model_measured']==measured and Path(z['replay'].split('#')[0]).is_file() for z in hits),v
    number='3215' if discovery else '3215.1'
    finish(w,w,number,label,PAGE)
    ck=w/'generation-checkpoint.jsonl'
    if ck.exists():
        assert w.resolve().is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve()) and ck.resolve().parent==w.resolve()
        assert [(r['case_id'],r['ids'],r['eos']) for r in lines(ck)]==[(r['case_id'],r['generated_ids'],r['eos']) for r in lines(w/'native-answers.jsonl')]
        print('Removing validated duplicate',ck,ck.stat().st_size,flush=True);ck.unlink()
    print(stage,'lookups and the GPT5 research memo verified.',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2],sys.argv[3])
    else:memo(sys.argv[2])
