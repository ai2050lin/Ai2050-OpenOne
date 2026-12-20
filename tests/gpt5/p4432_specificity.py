"""Retrospective paired effects of a single native MLP unit under fixed true addresses."""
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

def hierarchical(domain, triple, seed=4432):
    # Equal trials per triple and equal triples per domain in these experiments.
    pairs=sorted(set(zip(domain,triple)))
    unique=sorted(set(domain))
    g=len(unique);rng=np.random.default_rng(seed)
    order=np.array([np.flatnonzero((domain==d)&(triple==j)) for d,j in pairs])
    nd=len(pairs)//g
    assert nd==4 and order.size==len(domain)
    d=rng.integers(0,g,(3000,g,1))
    j=rng.integers(0,nd,(3000,g,nd))
    def boot(x):
        means=np.asarray(x)[order].mean(axis=1)
        return means[(d*nd+j).reshape(3000,-1)].mean(axis=1)
    return boot

def review(q,src,f):
    cases=q['cases'];core=cases[::9];n=len(core)
    rows=[json.loads(r) for r in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(r['case_id']==c['case_id'] for r,c in zip(rows,cases,strict=True))
    rec=[r for r in rows if 'scores' in r]
    assert len(rec)==n*3
    cfg=q['design'];tags=['main','unit','scalar','other','full','one','cut','ctrl','rotate']
    t=np.arange(3)
    a=np.array([[r['scores'][k] for k in tags] for r in rec]).reshape(n,3,len(tags),3,6).transpose(0,2,3,1,4)
    a=a[np.arange(n)[:,None],:,np.array([r['order'] for r in core]).argsort(1)].transpose(0,2,1,3,4)
    # axes: scenario, arm, edited role, queried role, vocabulary scores.
    logits=a[...,:4]
    pred=np.where((logits==logits.max(-1,keepdims=True)).sum(-1)==1,logits.argmax(-1),-1)
    expected=np.array([[r['predictions'][k] for k in tags] for r in rec]).reshape(n,3,len(tags),3).transpose(0,2,3,1)
    assert np.array_equal(expected,pred)
    y=np.array([r['gold'] for r in rec]).reshape(n,3,3).transpose(0,2,1)[:,None]
    valid=np.array([r['eligible'] for r in rec[::3]])
    good=pred==y
    top=a[...,5]==np.array(cfg['color_ids'])[y]
    agree=good.all((2,3));strict=top.all((2,3))
    protect=~np.eye(3,dtype=bool)
    old=np.array([cfg['colors'].index(r['old']) for r in core])[:,None,None]
    new=np.array([cfg['colors'].index(r['new']) for r in core])[:,None,None]
    block=pred[:,:,protect]
    goal=pred[:,:,t,t]
    np.savez_compressed(OUT/'map.npz',tags=tags,pred=pred,y=y,top=top,valid=valid)
    step('align',1,3)
    result={}
    for s in ('disc','confirm','lock'):
        mask=np.array([r['split']==s for r in core])
        use=mask&valid
        boot=hierarchical(*[np.array([r[k] for r in core])[mask] for k in ['g','j']])
        denom=boot(valid[mask])
        assert denom.min()>0
        def diff(x,i):
            val=x[:,i].astype(float)-x[:,0].astype(float)
            return [float(val[use].mean()),*np.quantile(boot((val*valid)[mask])/denom,[.025,.975]).tolist()]
        def gl(x,i):
            l=x[use,0];r=x[use,i]
            return [int((l&~r).sum()),int((~l&r).sum())]
        tab={}
        for i,key in enumerate(tags):
            harm=block!=old
            tab[key]=dict(j9=int(agree[use,i].sum()),top9=int(strict[use,i].sum()),
              top1=int(top[use,i].sum()),target_errors=int((goal[use,i]!=new[use,0]).sum()),
              protected_errors=int(harm[use,i].sum()),leak_new=int((block[use,i]==new[use,0]).sum()),
              protect_tie=int((block[use,i]<0).sum()),lost_gained9=gl(agree,i),
              lost_gained_protected=gl(~harm,i),lost_gained_target=gl(goal==new,i),
              joint_diff=diff(agree,i),risk_diff=diff(harm.mean(-1),i))
        result[s]=dict(n=int(use.sum()),table=tab)
    step('summarize',2,3)
    for i,r in enumerate(core):
        print(json.dumps(dict(family=r['family_id'],valid=bool(valid[i]),answers=pred[i].tolist(),
                              target=y[i,0].tolist(),top=top[i].tolist())),file=f)
    step('done',3,3)
    return result

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='specificity' and tag=='q14'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4432'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='address'
    sid=par['run_id']
    title='同色干预的末层神经元与单参数配对审计'
    crit=('Retrospective after margin and joint diverged. True addresses only. Compare frozen main with final unit ablation, '
          'scalar, magnitude control, full, one and read-head ablations. Align native scores to role labels. Eligible no-op groups only. '
          'Report four-way versus vocabulary top1, protected and target losses and gains, off-target writes of the new colour, ties, '
          'net changes in J9 and protected error with 3000 paired domain then triple resamples, ratio within resample. No new validation.')
    plan.update(title='P4432 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='去掉末层候选单元后若保护更差，新增误答是否主要为目标新色？',
        principle='逐组对齐各写入位置和问题，核对四选一与词表首选、目标和保护的损失与修复。',
        alternatives='读出先验、并列、不相关颜色变化、旧答案已错误、发现偏差。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4432-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','目标分差升高同时整组成功率下降。用原生分数复算保护损失与修复及全词表对照，追踪新增误答。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','query.npz','scalar.npz','case_results.jsonl']:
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
