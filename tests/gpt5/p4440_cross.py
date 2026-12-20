import sys, time, json, traceback, shutil
from pathlib import Path
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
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

from tools.provenance import provenance
def unpack(v):
    assert v.dtype==np.uint16
    return (v.astype(np.uint32)<<16).view(np.float32)

def review(src,f):
    qa=read(A/'questions.json');qb=read(src/'questions.json')
    left=qa['cases'];right=qb['cases']
    assert qa['snapshot']==qb['snapshot'] and len(left)==len(right)==400
    for a,b in zip(left,right):
        assert all(a[k]==b[k] for k in ['fid','language','frame','gold','query','purpose','noun'])
    names=np.array([r['noun'] for r in left[::4]])
    def features(p):
        with np.load(p/('read-compact.npz' if p==A else 'primary.npz')) as z:
            yield 'heads',np.concatenate([unpack(z['head_'+str(i)]) for i in [28,29,30,32]],axis=1)
            yield 'b34units',unpack(z['b34'])
            yield 'output',z['scores'][0,:,:11]
        for file in sorted(p.glob('states_*.npz')):
            n=int(file.stem.split('_')[-1])
            with np.load(file) as z:
                for j,hs in enumerate(z['states']):
                    yield 'noun'+str(n+j),unpack(hs[:,0])
                    yield 'answer'+str(n+j),unpack(hs[:,1])
    stats={};examples={};counter=0
    # Train on the first English prompt, one row per query. Apply to all four other-version rows.
    for (key,a),(same,b) in zip(features(A),features(src),strict=True):
        assert key==same and len(a)==400
        scores=[]
        for train,test in [(a,b),(b,a)]:
            x=train[::4].astype(float)
            gram=x@x.T
            w=x.T@np.linalg.solve(gram+.01*np.eye(100)*np.trace(gram)/100,np.eye(100))
            scale=np.sum(x*w.T,axis=1)
            assert scale.min()>0
            y=(test@(w/scale)).reshape(100,4,100)
            weak=y[np.arange(100),:,np.arange(100)].min(1)
            y[np.arange(100),:,np.arange(100)]=-np.inf
            strongest=y.max((0,1))
            ident=(names[:,None]==names[None,:])&~np.eye(100,dtype=bool)
            sibling=np.where(ident[:,None,:],y,-np.inf).max((0,1))
            scores.append((weak,strongest,sibling))
        weak,other,near=[np.stack(c) for c in zip(*scores)]
        sep=(weak>other).all(0); fixed=((weak>.5)&(other<.5)).all(0)
        within=(weak>near).all(0)&np.isfinite(near[0])
        stats[key]=dict(whole=int(sep[:86].sum()),part=int(sep[86:].sum()),
            fixed_whole=int(fixed[:86].sum()),fixed_part=int(fixed[86:].sum()),
            within=int(within[86:].sum()),part_one_way=[int(np.sum(w[86:]>o[86:])) for w,o,_ in scores])
        examples[key]=dict(watermelon_flesh=dict(weak=weak[:,87].tolist(),strongest=other[:,87].tolist(),
              same=near[:,87].tolist()))
        for j in range(100):
            print(json.dumps(dict(feature=key,case_id=left[4*j]['case_id'],noun=str(names[j]),part=left[4*j]['query'],
                min_target=weak[:,j].tolist(),max_other=other[:,j].tolist(),separated=bool(sep[j]),fixed=bool(fixed[j])),
                ensure_ascii=False),file=f)
        counter+=1
        if counter%16==0:step(key,counter,85)
    assert counter==85 and left[348]['noun']=='watermelon'
    save(OUT/'profile.json',dict(stats=stats,example=examples))
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4440,tool='p4440_cross'),
        heads=stats['heads'],head_example=examples['heads'],b34=stats['b34units'],output=stats['output'],
        limits='100 exposed query identities. Same English part wording across versions. No new semantic generalization. Both directions required separately.',
        selected={k:stats[k] for k in ['noun0','noun32','answer16','answer24','answer28','answer32','answer34','answer36','answer40']})

A=BASE/'routine-work/run-7be320jc'
def main():
    global OUT
    src=BASE/'routine-work'/sys.argv[2]
    OUT=BASE/'p4440'/'cross'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    early=read(A/'server-receipt.json')
    assert early['archive_state']=='server_verified' and early['readback_verified']
    title='旧题跨版本的部位保护上界与逐层比较'
    crit='Diagnostic only. For all 100 items fit the old uncentred normalized ridge with .01 mean diagonal from the first English row, transfer to the other version in both directions. Strict separation across every competitor, fixed .5; count only successes in both directions. Full residual at noun last and answer, heads, units and score. Same parts, different frames.'
    plan.update(title='P4440 '+title,objective=title,criteria=crit,
        hypothesis='跨问法时物名与部位可分性分别变化，检验旧八头。',principle='旧两版原场跨版本预测，禁止复采。',alternatives='重复部位短语，输出色词或问法泄漏。',
        analysis=dict(method_version='p4440-cross-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(other=early["run_id"],other_manifest=early["manifest_sha256"],source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4440-cross-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用两版原场，仅增加跨版本与逐层的同物保护比较。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','primary.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        for name in ['native-index.json','questions.json','read-compact.npz']:
            assert next(f['sha256'] for f in early['artifacts'] if f['name']==name)==file_sha(A/name)
        for k,v in read(A/'native-index.json')['originals'].items():assert file_sha(A/k)==v['sha256']
        assert next(f['sha256'] for f in par['artifacts'] if f['name']=='local-fields.json')==file_sha(src/'local-fields.json')
        for v in read(src/'local-fields.json')['local']:assert file_sha(src/v['name'])==v['sha256']
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=review(src,f)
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
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','profile.json':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
