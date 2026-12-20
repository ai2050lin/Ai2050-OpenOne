"""Retrospective error counts on actual generated notes."""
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
    records=[json.loads(x) for x in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    rows=q['cases'];n=len(rows);cfg=q['design'];ci=cfg['answers']
    assert cfg['arms']==['direct','neutral','generated','forced','stale','truth']
    assert all(a['case_id']==b['case_id'] for a,b in zip(records,rows,strict=True))
    with np.load(src/'generation.npz') as file:z=file['final'][...,:4].astype(float)
    p=np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,z.argmax(-1),-1)
    assert np.array_equal(p,np.array([v['pred'] for v in records]))
    old=np.array([r['init'] for r in rows]);mid=np.array([r['mid'] for r in rows]);y=np.array([r['gold'] for r in rows])
    wrong=np.array([a[[0,2,1] if r['program']=='ST' else [1,0,2]] for a,r in zip(old,rows)])
    forced=np.array([r['forced'] for r in records])
    ids=np.array([r['ids'] for r in records]);g=np.array([[ci.index(i) if i in ci else -1 for i in v] for v in ids])
    kinds=[]
    step('validated',1,3)
    for i,r in enumerate(rows):
        order=sorted(range(3),key=lambda j:r['text'].index('「'+r['names'][j]+'」'))
        v=g[i]
        kind=('malformed' if v.min()<0 else 'correct' if (v==mid[i]).all() else 'initial' if (v==old[i]).all()
           else 'other_order' if sorted(v)==sorted(old[i]) else 'repeated' if len(set(v))<3 else 'foreign')
        kinds.append(kind)
        print(json.dumps(dict(case_id=r['case_id'],kind=kind,listed_order=order,generated=v.tolist(),stale_expected=wrong[i].tolist(),
          stale=p[i,4].tolist(),truth=p[i,5].tolist())),file=f)
    kinds=np.array(kinds)
    diff=z[:,5]-z[:,4]
    def at(a):return np.take_along_axis(diff,a[:,:,None],2)[:,:,0]
    margin=(at(y)-at(wrong))/2
    step('paired',2,3)
    report={}
    for s in ('disc','confirm','lock'):
        u=np.array([r['split']==s for r in rows])
        pairs=(ids[u][::2]==ids[u][1::2]).all(1)
        t=p[u,5];v=p[u,4];gold=y[u];alt=wrong[u]
        a=t==gold;b=v==gold
        good=u&(mid==forced).all(1)
        relevant=gold!=alt
        assert np.all(relevant.sum(1)==2)
        rng=np.random.default_rng(4433);x=margin[u][relevant].reshape(-1,32).mean(1)
        j=rng.integers(0,len(x),(3000,len(x)))
        report[s]=dict(n=int(u.sum()),counts={k:int((kinds[u]==k).sum()) for k in ['malformed','correct','initial','other_order','repeated','foreign']},
           identical=int(pairs.sum()),forced=int(good.sum()),forced_both=int(good[u].reshape(-1,2).all(1).sum()),
           same_note_drift=int((p[good,3]!=p[good,5]).sum()),changed=int((t!=v).sum()),
           won=int((a&~b).sum()),lost=int((~a&b).sum()),informative=int(relevant.sum()),
           correct_vs_stale=[int(a[relevant].sum()),int(b[relevant].sum())],
           prefer_stale=[int((t==alt)[relevant].sum()),int((v==alt)[relevant].sum())],
           contrast=[float(x.mean()),*np.quantile(x[j].mean(1),[.025,.975]).tolist()])
    np.savez_compressed(OUT/'map.npz',delta=diff,m=margin,kind=kinds)
    step('summary',3,3)
    return report

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='notes' and tag=='q14'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4433'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='generate'
    sid=par['run_id']
    title='中间记录错误的形态与正确记录对旧记录的响应'
    crit=('Exposed prompts. Count equality of generated tokens for S and T, classify malformed, correct, initial, other permutation, '
          'repeated and foreign. Compare external single reads and check drift for identical inputs. '
          'When true vs stale records imply different final answers measure response in four-way score contrast on those roles. '
          'Separate changed, gained and lost answers. 3000 surname resamples. Descriptive only.')
    plan.update(title='P4433 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='即便一次问一个的记录正确，自写记录仍可能重复、照抄或对指令不敏感。正确和旧记录可能只改变分数。',
        principle='固定后继、提问、长度，对比正确记录与旧状态，单独计数实际词元。',
        alternatives='格式、复制、顺序混淆、分数舍入、指令歧义。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4433-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用实际生成的记录，区分照抄、颜色重复和先后次序，统计正确记录与旧记录的答案变化。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','generation.npz']:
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
