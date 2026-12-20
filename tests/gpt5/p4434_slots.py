"""Retrospective audit of emitted and teacher-forced strings, including full-vocabulary decisions."""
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
    rows=q['cases'];cfg=q['design']
    a=[json.loads(l) for l in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(x['case_id']==v['id'] for x,v in zip(rows,a,strict=True))
    with np.load(src/'scores.npz') as d:z=d['candidates'];y=d['labels']
    step('aligned',1,3)
    n=len(rows)//3;records=[]
    for j,r in enumerate(rows):
        i,k=divmod(j,3);start=[0,8,20][k];length=[4,6,30][k];slots=[[0,1,2],[0,2,4],[6,16,26]][k]
        v=z[i,start:start+length];w=z[i,start+length:start+2*length]
        Y=y[i,start:start+length];W=y[i,start+length:start+2*length]
        assert Y.tolist()==r['truth']['tokens'] and W.tolist()==r['stale']['tokens']
        correct=(v[:,4]==Y)&(v[:,6]>v[:,7])
        old=(w[:,4]==W)&(w[:,6]>w[:,7])
        moved=(Y!=W)[slots]
        assert moved.sum()==(0 if r['op']=='I' else 2)
        same=correct[slots]
        delta=v[:,8].astype(float)-w[:,8]
        d=dict(id=r['case_id'],form=r['form'],op=r['op'],split=r['split'],all_slots=bool(same.all()),
            closed=bool(correct.all()),old_all_slots=bool(old[slots].all()),old_closed=bool(old.all()),
            first_moved=bool(moved[0]),first=bool(same[0]),first_old=bool(old[slots][0]),
            first_gap=float(delta[slots][0]),color_gap=float(delta[slots].sum()),text_gap=float(delta.sum()-delta[slots].sum()),
            all_previous=bool(same[:2].all()),slot_logp=v[slots,8].tolist(),
            emitted_correct=a[j].get('complete'),emitted_old=a[j].get('copy'))
        if k!=2:
            if d['closed']:assert d['emitted_correct']
            if d['old_closed']:assert d['emitted_old']
        records.append(d)
        print(json.dumps(d),file=f)
    step('paths',2,3)
    report={}
    for s in ['disc','confirm','lock']:
        table={}
        for form in cfg['forms']:
            group=[r for r in records if r['split']==s and r['form']==form]
            h={}
            for name,ops in [('swap',['S','T']),('initial',['I']),('explicit',['stateS','stateT'])]:
                subset=[r for r in group if r['op'] in ops]
                u=[r for r in subset if r['first_moved']]
                v=[r for r in subset if not r['first_moved']]
                h[name]=dict(n=len(subset),moved=len(u),first_moved_correct=sum(r['first'] for r in u),
                     first_moved_initial=sum(r['first_old'] for r in u),first_same_correct=sum(r['first'] for r in v),
                     all_slots=sum(r['all_slots'] for r in subset),closed=sum(r['closed'] for r in subset),
                     old_slots=sum(r['old_all_slots'] for r in subset),old_closed=sum(r['old_closed'] for r in subset),
                     prefix2=sum(r['all_previous'] for r in subset),color=float(np.mean([r['color_gap'] for r in subset])),
                     rest=float(np.mean([r['text_gap'] for r in subset])))
            table[form]=h
        report[s]=table
    np.savez_compressed(OUT/'map.npz',true=y,scores=z[:,:,8],winner=z[:,:,4])
    step('done',3,3)
    return report

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='slots' and tag=='q14'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4434'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='serial'
    sid=par['run_id']
    title='颜色位置全词表选择与其余格式概率拆分'
    crit=('Post-hoc first requested color by whether that role changed, exact top1 at three externally scaffolded slots '
          'vs full text including all words, and conditional log likelihood ratio decomposition. No new decoding or confirmatory claim.')
    plan.update(title='P4434 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='第一色即受提示影响，提供逐名骨架时颜色可答而整句未必能自发生成。',
        principle='同一请求顺序，核对首项需改变的子集和全词表唯一最高。逐项累加正确及初态路径的对数概率。',
        alternatives='已有提示词、顺序偏好、正确前缀和答案长度。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4434-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用已归档的完整词元分数，检查首个改色位置和逐名骨架的全词表实选，拆开格式词和颜色词。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','scores.npz']:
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
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
