"""Registered post-hoc comparison of matched prompt variants in Gemma3."""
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
    data={};headers=[];stats={}
    C=q['design']['colors']
    core=q['cases'][::9]
    for arm,w in WORK.items():
        rc=read(w/'server-receipt.json')
        for name in ['questions.json','case_results.jsonl','conclusion.json','prototype.npz','selection.npz']:
            assert next(a['sha256'] for a in rc['artifacts'] if a['name']==name)==file_sha(w/name)
        cases=read(w/'questions.json')['cases']
        assert all(r['case_id']==c['case_id'] and r['old']==c['old'] and r['new']==c['new'] and r['order']==c['order'] and r['tags']==c['tags']
                   for r,c in zip(q['cases'],cases,strict=True))
        if arm=='tag':
            for r,c in zip(q['cases'],cases,strict=True):
                assert sum(i!=j for i,j in zip(r['ids'],c['ids'],strict=True))==2*int(r['cue']=='query')
        assert read(w/'conclusion.json')['anchor_pass']
        assert file_sha(w/'selection.npz')==file_sha(src/'selection.npz')
        if arm!='bare':assert file_sha(w/'prototype.npz')==file_sha(src/'prototype.npz')
        rec=[json.loads(x) for x in (w/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
        assert all(r['case_id']==c['case_id'] for r,c in zip(rec,cases,strict=True))
        rows=[r for r in rec if 'gold' in r]
        n=len(core)
        y=np.array([r['gold'] for r in rows]).reshape(n,3,3)
        p=np.array([r['predictions']['auto_tag'] for r in rows]).reshape(y.shape)
        init=np.array([r['base'] for r in rows]).reshape(n,3)
        old=np.array([C.index(r['old']) for r in core])[:,None]
        correct=(p==y)
        data[arm]=dict(initial=(init==old).sum(1),ties=(init<0).sum(1),joint=correct.all((1,2)),
                 target=correct[:,np.eye(3,dtype=bool)].sum(1),safe=correct[:,~np.eye(3,dtype=bool)].sum(1))
        if arm!='bare':assert (data[arm]['initial']==3).all()
    step('align',1,3)
    np.savez_compressed(OUT/'map.npz',**{k+'_'+ky:x for k,d in data.items() for ky,x in d.items()})
    for s in ['disc','confirm','lock']:
        mask=np.array([r['split']==s for r in core])
        def v(k,f):return data[k][f][mask].astype(int)
        boot=hierarchical(*[np.array([r[l] for r in core])[mask] for l in ['g','j']])
        report={}
        for a in data:
            report[a]={key:int(v(a,key).sum()) for key in data[a]}
        d=v('focus','joint')-v('tag','joint')
        report['paired']=dict(n=len(d),gain=int((d>0).sum()),loss=int((d<0).sum()),
            interval=[float(d.mean()),*np.quantile(boot(d),[.025,.975]).tolist()])
        stats[s]=report
    step('summarize',2,3)
    for i,r in enumerate(core):
        print(json.dumps(dict(family=r['family_id'],values={k:{a:int(x[i]) for a,x in d.items()} for k,d in data.items()})),file=f)
    step('done',3,3)
    return stats

def main():
    global OUT, WORK
    tag,mode,run=sys.argv[1:4]
    assert mode=='measure' and tag=='gem'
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
    WORK=dict(focus=src,tag=BASE/'routine-work'/sys.argv[5],bare=BASE/'routine-work'/sys.argv[6])
    parents={}
    for name,w in WORK.items():
        rc=read(w/'server-receipt.json')
        assert rc['readback_verified'] and rc['archive_state']=='server_verified'
        assert rc['plan_sha256']==digest(read(w/'protocol.json'))
        parents[name]=dict(source=rc['run_id'],manifest=rc['manifest_sha256'])
    title='Gemma 等长提示的配对复核'
    crit=('Post-hoc audit after large changes in J9. All 3 parent runs already exposed. Compare focus vs tag on same group '
          'with identical prototypes, QK and input except two tokens. Paired J9 gains/losses, 3000 domain/triple bootstrap and '
          'target vs protection errors. Count initial correct and ties in bare version. No independent validation.')
    plan.update(title='P4432 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='等长指令中关注底色相对关注代号是否仍可提高同色编辑联合正确率？',
        principle='对齐每个初态及地址，核对两个词元差异、原型和选位哈希，保留逐组胜负。',
        alternatives='任务提示词、字面重复、位置、问句注意力与四选一偏好。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(parents=parents,source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4432-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','比较同等长度查看底色和查看代号的同一批写入原型与问句结果，分开统计新增和修复，复用已开封数据。',sid)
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
