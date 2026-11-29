from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from close_sibling_capacity import common_roles,finish,PAGE,ROOT,verify
from deploy.test_archive_client import Client
from unaided_pear_alias import OUT,WHY,read,lines,save,file_sha
from build_object_colour_index import lookup

w=Path(read(OUT/'work.json')['work']).resolve(strict=True)
if sys.argv[1]=='archive':
    b=read(w/'browser.json');assert b['cases']==b['checked']==len(read(w/'lookup.json')) and b['oldMissing'] and b['blankMissing'] and b['empty'] and not b['errors']
    roles={a['name']:a['role'] for a in read(w/'initial-receipt.json')['artifacts']}
    roles.update({a['path']:a['role'] for a in read(w/'artifacts.json')['files']})
    roles.update(common_roles());roles['view-labels.json']='derived'
    for n in ('repaired-unaided_pear_score.py','initial-receipt.json','scoring-recovery.json'):roles[n]='reproducibility'
    for n in ('run_pear_alias.py','close_pear_alias.py','recover_pear_archive_manifest.py'):
        shutil.copyfile(Path(__file__).with_name(n),w/n);roles[n]='reproducibility'
    for n in ['unaided_pear_alias.py','unaided_pear_review.py','unaided_bilingual_view.html','test_pear_alias_replay.cjs','build_object_colour_index.py']:
        shutil.copyfile(ROOT/'tests/gpt5'/n,w/n);roles[n]='reproducibility'
    client=Client(token_file=sys.argv[2]);parent=read(w/'registration.json')['id'];plan=read(w/'protocol.json')
    def submit(rid,status,reason):
        manifest=w/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
        state=client.request('/runs/'+rid)
        expected={n:file_sha(w/n) for n in roles}
        current=state.get('receipt') or {}
        if {a['name']:a['sha256'] for a in current.get('artifacts',[])}!=expected:
            client.submit(rid,manifest,status,reason,current.get('manifest_sha256'))
        got=client.request('/runs/'+rid+'/receipt?verify=true')
        assert got['readback_verified'] and not got['missing_core_roles'] and expected=={a['name']:a['sha256'] for a in got['artifacts']}
        return got
    parent_receipt=submit(parent,'failed','采集、评分完成。首次后处理归档清单报错；同一运行保留首次执行状态，补齐源文件和原值。')
    save(w/'acquisition-receipt.json',parent_receipt)
    child='pear-alias-recovery-'+parent_receipt['plan_sha256'][:20]
    reason=WHY+' 在已保存原场上独立重跑冻结评分并完成清单修复，不增加任何样本。'
    if not (w/'analysis-preflight.json').exists():save(w/'analysis-preflight.json',client.preflight(plan))
    pre=read(w/'analysis-preflight.json')
    assert any(r['run_id']==parent and 'same_acquisition_key' in r['reasons'] for r in pre['matches'])
    reg=client.start(pre,child,'analysis_only',reason,parent)
    save(w/'analysis-registration.json',{k:reg[k] for k in ('id','source_run_id','reason','decision','preflight_id')})
    import subprocess
    subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).with_name('recover_pear_archive_manifest.py'))],check=True)
    for n in ('acquisition-receipt.json','analysis-preflight.json','analysis-registration.json'):roles[n]='reproducibility'
    receipt=submit(child,'completed',reason);save(w/'server-receipt.json',receipt)
    done=read(w/'readback.json') if (w/'readback.json').exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending={pool.submit(verify,client,w,a):a for a in receipt['artifacts'] if done.get(a['name'])!=a['sha256']}
        for future in as_completed(pending):
            done[pending[future]['name']]=future.result();save(w/'readback.json',done);print('read back',len(done),'/',len(roles),flush=True)
    assert done=={a['name']:a['sha256'] for a in receipt['artifacts']}
    assert all(done[a['name']]==a['sha256'] for a in parent_receipt['artifacts'])
    match=next(r for r in client.preflight(plan)['matches'] if r['run_id']==child)
    assert match['suggestion']=='reuse_results' and match['new_validation']==reason
    listing=client.request('/runs?method=unaided-pear-alias-stage.v1&limit=20')
    assert {parent,child}<={r['id'] for r in listing['items']}
    save(w/'closeout.json',dict(run=child,acquisition=parent,original_execution='failed at manifest assembly',work=w.relative_to(ROOT).as_posix(),
         receipt=receipt['receipt_sha256'],artifacts=len(done),missing=receipt['missing_core_roles'],review=receipt['evidence_status'],duplicate=match,reason=reason))
    shutil.copyfile(w/'closeout.json',OUT/'closeout.json')
elif sys.argv[1]=='memo':
    for name in ('Calebasse Bosc',"Beurre d'Apremont","Williams' Bon Chretien"):
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        hits=[json.loads(z) for z in buf.getvalue().splitlines() if '无档案梨品种异名与果皮色' in z]
        assert len({h['case'] for h in hits})==6 and all(Path(h['replay'].split('#')[0]).is_file() for h in hits)
    finish(w,w,3210,'无档案时梨的真实异名、果皮两阶段与物类默认答案',PAGE)
    checkpoint=w/'generation-checkpoint.jsonl'
    if checkpoint.exists():
        assert w.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve()) and checkpoint.resolve().parent==w
        assert [(x['case_id'],x['ids'],x['eos']) for x in lines(checkpoint)]==[(x['case_id'],x['generated_ids'],x['eos']) for x in lines(w/'native-answers.jsonl')]
        print('Removed verified duplicate checkpoint bytes',checkpoint.stat().st_size);checkpoint.unlink()
    print('Verified aliases and the GPT5 research memo.')
