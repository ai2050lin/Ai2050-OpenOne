"""Close an interrupted score serialization from the registered free answers, without inference."""
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

from flag_band_sources import D, ROOT, checked_dir, digest, file_sha, read, rows, save, validate_plan, write_lines
from deploy.test_archive_client import Client

PARENT = ROOT/'tests/gpt5/result/routine-work/run-appyd6oh'
WORK = PARENT.with_name('flag-band-score-3164')
DIR = D/'model'
HERE = Path(__file__).resolve()
sys.path.insert(0, str(ROOT/'tests/gpt5_temp'))
from readback_produce_state import verify


def register(client):
    checked_dir(WORK, 200*2**20, operation='用已归档回答和原场复核冻结判据')
    old = read(PARENT/'protocol.json')
    prior = read(PARENT/'server-receipt.json')
    parent = client.request('/runs/'+prior['run_id']+'/receipt?verify=true')
    assert prior['receipt_sha256'] == parent['receipt_sha256'] and parent['readback_verified']
    plan = old | dict(title='原档复算：真实旗帜组成色、双向顺序与单个位置',entrypoint_sha256=file_sha(HERE))
    plan['analysis'] = old['analysis'] | dict(method_version='qwen14-flag-bands-order-index.score-serialization.v1',
        code_sha256=file_sha(HERE),required_artifact_roles=['case_results','native_field','questions','protocol','script'],
        selection=old['analysis']['selection'] | dict(parent=prior['run_id'],rule='Use archived scorer without changing predicates. Convert NumPy scalar results to JSON primitives after scoring. Never run inference. Close only if both stages already recorded suffice to establish the old stopping rule.'))
    assert validate_plan(plan)[0]==validate_plan(old)[0]
    save(WORK/'protocol.json',plan)
    check=client.preflight(plan);save(WORK/'preflight.json',check)
    rid='flag-band-score-'+digest(plan)[:19]
    reg=client.start(check,rid,'analysis_only','原采集的 A 判定在写 NumPy 布尔值时中断；复用全部归档原答及原生激活，只修复结果编码，保留原运行失败和未开封的第二批。',prior['run_id'])
    save(WORK/'registration.json',reg)
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes=dict(zip([x['name'] for x in parent['artifacts']],pool.map(lambda x:verify(client,PARENT,x),parent['artifacts'])))
    save(WORK/'parent-readback.json',dict(run=prior['run_id'],receipt=prior['receipt_sha256'],hashes=hashes))
    print(rid,'parent artifacts',len(hashes),flush=True)


def recover():
    registration=read(WORK/'registration.json')
    checked=read(WORK/'parent-readback.json')
    for name, sha in checked['hashes'].items():
        assert file_sha(PARENT/name)==sha
    qs=rows(PARENT/'questions.jsonl')
    actual=rows(PARENT/'case_results.jsonl')
    stages={q['stage'] for q in actual}
    assert stages=={'calibration','A'} and len(actual)==len({q['case_id'] for q in actual})
    assert {q['case_id'] for q in actual}=={q['case_id'] for q in qs if q['stage'] in stages}
    measure=runpy.run_path(str(PARENT/'test.py'))['statistics']
    results={};pairs=[]
    for stage in ('calibration','A'):
        gate,objects=measure([q for q in actual if q['stage']==stage],qs)
        results[stage]=json.loads(json.dumps(gate,default=lambda x:x.item(),allow_nan=False))
        pairs.extend(objects)
    assert results['calibration']==read(PARENT/'conclusion.json')['gates']['calibration']
    assert results['calibration']['format_pass'] and not results['A']['passed']
    missing=[{k:q[k] for k in ('case_id','code','task','frame','stage','expected','family_id')}
        | dict(missing='A 中没有一项在两种问法共同过门，依冻结规则不开 B。') for q in qs if q['stage']=='B']
    save(WORK/'conclusion.json',dict(run=registration['id'],parent=checked['run'],state='completed',
        prepared=len(qs),measured=len(actual),unopened=len(missing),confirmed=[],gates=results,
        recovery='Original raw collection retained as failed. No new forward pass. NumPy booleans serialized after executing frozen parent scorer.'))
    save(WORK/'paired-scores.json',pairs);write_lines(WORK/'case_results.jsonl',actual+missing)
    for name in ['questions.jsonl','sources.zip',*[n for n in checked['hashes'] if n.endswith('.npz')]]:
        target=WORK/name
        if not target.exists():os.link(PARENT/name,target)
        assert file_sha(target)==checked['hashes'][name]
    shutil.copyfile(PARENT/'test.py',WORK/'raw-scorer.py')
    shutil.copyfile(PARENT/'output.log',WORK/'acquisition.log')
    shutil.copyfile(HERE,WORK/'test.py')
    save(WORK/'output.log',dict(parent=checked['run'],archive_artifacts=len(checked['hashes']),cpu_only=True,
        stages=sorted(stages),open_next=False,measured=len(actual),unopened=len(missing)))


def submit(client):
    report=read(WORK/'conclusion.json');rid=report['run'];files={
        'test.py':'script','protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results',
        'output.log':'log','acquisition.log':'log','conclusion.json':'results','paired-scores.json':'results',
        'raw-scorer.py':'reproducibility','sources.zip':'reproducibility','preflight.json':'reproducibility',
        'parent-readback.json':'reproducibility','registration.json':'reproducibility',
        '旗面列色与按位置取色.md':'derived','物品条带-3D.html':'derived','band-browser.json':'reproducibility',
        'band-validation.json':'reproducibility','band-audit.json':'evidence','band-lookup.json':'derived'}
    for name in ('flag_band_model_audit.py','flag_band_review.py','flag_band_replay.html','test_flag_band.cjs'):
        shutil.copyfile(HERE.with_name(name),WORK/name);files[name]='reproducibility'
    files.update({p.name:'native_field' for p in WORK.glob('*.npz')})
    assert not read(WORK/'band-browser.json')['errors']
    save(WORK/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in files.items()]))
    receipt=client.submit(rid,WORK/'archive-files.json','completed','沿用原方案停门，288 道已测原题复算，未开封 164 题；保留采集失败日志及全部原生读数。')
    assert receipt['readback_verified'] and not receipt['missing_core_roles']
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes=dict(zip([x['name'] for x in receipt['artifacts']],pool.map(lambda x:verify(client,WORK,x),receipt['artifacts'])))
    assert hashes=={n:file_sha(WORK/n) for n in files};save(DIR/'readback.json',hashes)
    plan=read(WORK/'protocol.json')
    run=next(r for r in client.request('/runs?'+urlencode(dict(method=plan['analysis']['method_version'])))['items'] if r['id']==rid)
    dup=next(x for x in client.preflight(plan)['matches'] if x['run_id']==rid)
    save(DIR/'closeout.json',dict(run=rid,parent=report['parent'],receipt=receipt['receipt_sha256'],artifacts=len(hashes),
        review=receipt['evidence_status'],missing=receipt['missing_core_roles'],duplicate=dup,reason=run['reason'],work=WORK.relative_to(ROOT).as_posix()))
    print(rid,len(hashes),'readbacks',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='recover':recover()
    else:
        operation={'register':register,'submit':submit}[sys.argv[1]]
        operation(Client(token_file=sys.argv[2]))
