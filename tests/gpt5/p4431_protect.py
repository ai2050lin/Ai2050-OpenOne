"""Exploratory paired protection accounting on three-attribute trials."""
import sys, time, json, traceback, shutil, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
def review(q,src,f):
    from collections import defaultdict,Counter
    rows=q['cases']
    rec=[json.loads(s) for s in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    initial={};results=defaultdict(Counter)
    for r,a in zip(rows,rec,strict=True):
        assert r['case_id']==a['case_id']
        key=r['family_id'],r['query']
        x,y=r['edit'],r['query'];w=r['task']
        if x==-1:
            initial[key]=(a['ok'],r['answer'])
            continue
        if x==y:continue
        before,answer=initial[key];assert answer==r['answer']
        kind='same_attribute' if x%w==y%w else ('same_part' if x//w==y//w else 'neither')
        mark=('correct' if before else 'wrong')+'_'+('correct' if a['ok'] else 'wrong')
        for suffix in ['','_'+str(y%w)]:
            results[r['split']+str(w)+'_'+kind+suffix][mark]+=1
        print(json.dumps(dict(case_id=r['case_id'],change=mark,group=kind)),file=f)
    assert sum(results['lock3_same_attribute'].values())==360
    assert sum(results['lock3_same_part'].values())==720
    assert sum(results['lock3_neither'].values())==720
    step('paired',1,1)
    return dict(counts=dict(results))
def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='scale'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4431'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='scale'
    sid=par['run_id']
    title='多属性保护答案的配对损失与纠正'
    crit=('Retrospective stratification by unchanged query correctness before an update, per width and type. '
        'Separate correct to incorrect, incorrect to correct, both correct and both incorrect. '
        'Counts at question level only. Do not treat paired rows as independent observations.')
    plan.update(title='P4431 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='贴纸上其他数值被误答，部分可能在指令出现前已不可读。',
        principle='将每一个保护查询和同一事实下无更新的相同查询配对，分开失去正确答案和获得正确答案。',
        alternatives='无操作即失败、句长、重复词、问题先验和题材变化。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4431-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','补充基线正确到修改后错误的配对计数，避免把未读对的初态误判成保护失败。回顾性诊断。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','query.npz','forecast.npz','case_results.jsonl']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        q=read(OUT/'questions.json')
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=review(q,src,f)
        json.dumps(report,allow_nan=False)
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        step(status,1,1)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.json':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','map.npz':'derived','example.npz':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report,ensure_ascii=False))
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
