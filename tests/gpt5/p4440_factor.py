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

def features(src):
    side=['pilot','panel']
    def stack(suffix,key):
        with np.load(src/('pilot_'+suffix)) as a,np.load(src/('panel_'+suffix)) as b:
            return np.concatenate([unpack(a[key]),unpack(b[key])])
    yield 'heads',np.concatenate([stack('native.npz','b'+str(b)) for b in (28,29,30,32)],1)
    yield 'units',stack('native.npz','b34')
    with np.load(src/'scores.npz') as z:yield 'scores',z['scores'][:,:11]
    for ith in (0,8,16,24,28,32,34,36,40):
        name='states_%02d.npz'%(ith//8*8)
        with np.load(src/('pilot_'+name)) as x,np.load(src/('panel_'+name)) as y:
            block=np.concatenate([unpack(z['states'][ith%8]) for z in (x,y)])
        for pos in [1,2,3]:
            yield f'h{ith}_'+['first','second','newline','answer'][pos],block[:,pos]
def ridge(a,b,y):
    # No test centering or use of the observed labels of a test sample.
    a=a.astype(float);b=b.astype(float)
    avg=a.mean(0);center=y.mean(0)
    x=a-avg
    gram=x@x.T
    lam=max(.01*np.trace(gram)/len(x),1e-8)
    return ((b-avg)@x.T)@np.linalg.solve(gram+lam*np.eye(len(x)),y-center)+center
def review(src,f):
    q=read(src/'questions.json');rows=q['cases']
    assert len(rows)==248 and read(src/'conclusion.json')['pilot_pass']
    item=np.array([r['item'] for r in rows]);role=np.array([r['role'] for r in rows])
    form=np.array([r['form'] for r in rows]);genus=np.array([r['genus'] for r in rows])
    target=[i for i in range(60) if i%3!=2]
    group=[x['genus'] for x in q['design']['foods']]
    table={};selector={}
    for ctr,(site,z) in enumerate(features(src)):
        assert len(z)==248 and np.isfinite(z).all()
        predictions={k:np.zeros((248,60)) for k in ['joint','minimum','addition']}
        for w in range(2):
            tr=(form==w)&(item>=0);te=form!=w
            assert tr.sum()==120 and te.sum()==124
            y=np.eye(60)[item[tr]*3+role[tr]]
            predictions['joint'][te]=ridge(z[tr],z[te],y)
            ids=tr&(role==2)
            objects=ridge(z[ids],z[te],np.eye(20)[item[ids]])
            for i,g in enumerate(group):
                eligible=tr&(genus!=g)
                parts=ridge(z[eligible],z[te],np.eye(3)[role[eligible]])
                predictions['minimum'][te,i*3:i*3+3]=np.minimum(objects[:,i,None],parts)
                predictions['addition'][te,i*3:i*3+3]=(objects[:,i,None]+parts)/2
        # Only held-out rows in each fold. Both directions must succeed independently.
        for method,r in predictions.items():
            hits=[]
            for j in target:
                mine=(item==j//3)&(role==j%3)
                folds=[]
                for w in [0,1]:
                    test=form==w; pos=test&mine; neg=test&~mine
                    assert pos.sum()==2 and neg.sum()==122
                    folds.append([float(r[pos,j].min()),float(r[neg,j].max()),float(abs(r[neg,j]).max())])
                hit=[all(m>p for m,p,u in folds),all(m>.5 and p<.5 for m,p,u in folds),all(m>.5 and u<.1 for m,p,u in folds)]
                hits.append(hit)
                print(json.dumps(dict(case_id=f'{site}-{method}-{j}',site=site,method=method,noun=q['design']['foods'][j//3]['name'],
                    role=j%3,folds=folds,passes=hit)),file=f)
                if j==1:selector[site+'_'+method]=folds
            table.setdefault(site,{})[method]=np.array(hits,int).sum(0).tolist()
        if ctr%5==0:step(site,ctr+1,30)
    save(OUT/'profile.json',dict(stats=table,watermelon_flesh=selector))
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4440,tool='p4440_factor'),
        counts='out of 40 part queries, [strict gap, fixed half threshold, target>.5 and absolute background<.1]. Both held-out order pairs in both directions.',
        results=table,limits='Representation diagnostic for known names. Role and name are external training labels only. Second-cue and newline sites require span information. No edit or semantic truth claim.')
def main():
    global OUT
    src=BASE/'routine-work'/sys.argv[2]
    OUT=BASE/'p4440'/'factor'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='同一物体换部位说法后的选择性'
    crit='Exposed descriptors. Per form use opposite form in both orders as test. Fit centred .01 mean-diagonal ridge on full 20x3 panel, both orders. Compare direct identity and min of separate entity and part scores. Entity score only from training whole cues, role score excludes target genus. Include all four anonymous controls in competitor pool. Count all-direction strict gap and fixed 0.5; include absolute leakage. Geometric diagnosis only, baseline-ineligible prompts never count as causal evidence.'
    plan.update(title='P4440 '+title,objective=title,criteria=crit,
        hypothesis='物名与部位各自辨认后联合判定，可能比直接学习联合标签更稳。',principle='用两种问法互为留出，区分新增部位同义词、原生回答位置和显式部位索引的作用。复用封存激活。',alternatives='物名记忆、部位短语、颜色频率或问法混杂。',
        analysis=dict(method_version='p4440-factor-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4440-factor-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','用两种问法互为留出，区分新增部位同义词、原生回答位置和显式部位索引的作用。复用封存激活。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','scores.npz','local-fields.json']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        for v in read(src/'local-fields.json')['files']:assert file_sha(src/v['name'])==v['sha256']
        import gzip
        with gzip.open(OUT/'case_results.jsonl.gz','wt',encoding='utf8') as f:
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
               'output.log':'log','conclusion.json':'results','case_results.jsonl.gz':'case_results','profile.json':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
