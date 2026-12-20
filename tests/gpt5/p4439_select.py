import sys, time, json, traceback, shutil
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

"""CPU audit of P4439 frozen bilingual colour responses. No new model observations."""
import itertools
import numpy as np
from tools.provenance import provenance
from collections import Counter, defaultdict



from scipy.stats import binomtest
def unpack(v):
    assert v.dtype==np.uint16
    return (v.astype(np.uint32)<<16).view(np.float32)


def review(src,f):
    q=read(src/'questions.json');cfg=q['design'];rows=q['cases']
    n=cfg['size']
    assert n==86 and read(src/'conclusion.json')['primary_valid']
    assert all(len({r['fid'] for r in rows[i:i+4]})==1 for i in range(0,len(rows),4))
    assert all((r['language'],r['frame'])==[('en',0),('en',1),('zh',0),('zh',1)][i%4] for i,r in enumerate(rows))
    y=np.array([r['gold'] for r in rows[:n*4:4]])
    obj=[r['noun'] for r in rows[:n*4:4]]
    part=np.array([r['noun'] for r in rows[n*4:]])
    with np.load(src/'read.npz') as z:
        features={f'h{b}':unpack(z['head_'+str(b)]) for b in (28,29,30,32)}
        features.update(heads=np.hstack(list(features.values())),units51=unpack(z['b34']),
            units39=unpack(z['b39']),output=z['scores'][0,:,:11])
    with np.load(src/'states_00.npz') as z:features['embedding']=unpack(z['states'][0,:,0])
    step('load',1,3)
    results={}; details=[dict(noun=r['noun'],case_id=r['case_id'],response={}) for r in rows]
    def analyze(name,v):
        # This is a held-out specificity audit, never use the evaluation threshold for actual editing.
        m=v[:4*n].reshape(n,4,n)
        a=m[:,1:,:]
        target=np.einsum('iji->ij',a)
        assert target.shape==(n,3)
        other=a.copy()
        other[np.arange(n),:,np.arange(n)]=-np.inf
        # The actual question is leakage from a single object selector over all other probes.
        mx=other.max((0,1))
        near=np.where((y[:,None]==y[None,:])[:,None,:],other,-np.inf).max((0,1))
        weakest=target.min(1)
        eligible=near>-np.inf
        parts={k:dict(peak_on_same=float(v[4*n:][part==k,j].max()),weakest=float(weakest[j]))
               for j,k in enumerate(obj) if (part==k).any()}
        results[name]=dict(top1_new=((a.argmax(2)==np.arange(n)[:,None])&((a==a.max(2,keepdims=True)).sum(2)==1)).sum(0).tolist(),
            same_n=int(eligible.sum()),same_only=int(((weakest>near)&eligible).sum()),
            globally_separable=int((weakest>mx).sum()),fixed_half=int(((weakest>.5)&(mx<.5)).sum()),
            target_median=np.median(target,axis=0).tolist(),max_other_median=float(np.median(mx)),
            part_count=len(parts),parts_separable=int(sum(r['weakest']>r['peak_on_same'] for r in parts.values())))
        for rec,scores in zip(details,v,strict=True):
            rec['response'][name]=[float(z) for z in scores]
    for k,values in features.items():
        x=values.astype(np.float64)
        train=x[:n*4:4]
        gram=train@train.T
        ridge=.01*np.trace(gram)/n
        w=train.T@np.linalg.solve(gram+ridge*np.eye(n),np.eye(n))
        scale=(train*w.T).sum(1)
        assert min(scale)>0
        analyze(k,x@(w/scale))
        if k in ('heads','units39','h32'):
            chosen=np.argsort(-abs(w),axis=0,kind='stable')[:32]
            slim=np.zeros_like(w)
            np.put_along_axis(slim,chosen,np.take_along_axis(w,chosen,axis=0),axis=0)
            size=(train*slim.T).sum(1)
            if min(size)>0:analyze(k+'_32',x@(slim/size))
    step('ridge',2,3)
    outputs={k:np.asarray([row['response'][k] for row in details],np.float64) for k in results}
    np.savez_compressed(OUT/'outputs.npz',**outputs)
    for i,d in enumerate(details):
        print(json.dumps(dict(case_id=d['case_id'],noun=d['noun'],row=i,
            scores_at_target={k:float(matrix[i,obj.index(d['noun'])]) if d['noun'] in obj else None for k,matrix in outputs.items()}),
            ensure_ascii=False,allow_nan=False),file=f)
    extract={}
    for key in ['watermelon','spinach','banana']:
        j=obj.index(key)
        focus=details[4*j:4*j+4]+[r for r in details[4*n:] if r['noun']==key]
        extract[key]={k:[float(r['response'][k][j]) for r in focus] for k in results}
    save(OUT/'profile.json',dict(index=obj,examples=extract))
    step('done',3,3)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4439,tool='p4439_select'),
        n=n,report=results,limitations='Readout from one nominal prompt per known object, including class competitors, full budget tracked. Fixed normalized half threshold and optimistic gap. No parameter edits. B39 elements and heads reflect split sham. Same noun part questions all treated as separate scope.')
def main():
    global OUT
    src=BASE/'routine-work'/sys.argv[2]
    OUT=BASE/'p4439'/'selector'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='对象检索和单条颜色修改所需的选择性有多远'
    crit=('Exploratory old families. Bias-free ridge using one English frame per object, lambda=.01 mean diagonal, output rescale to one on train diagonal. Compare all 86 names and the second EN and both translated frames. Fixed threshold .5, optimistic peak protection on same colour and all other names. Preserve part questions separately. Sparse controls keep 32 absolute weights with positive train response. No inference of edited behaviour.')
    plan.update(title='P4439 '+title,objective=title,criteria=crit,
        hypothesis='按名称分类正确的特征也足以用一个固定阈值仅选中目标事实。',principle='每个读取器分别问能否跨名称超过同色、其他物体以及本物其他部位。',alternatives='分类与定位分离，名称强于部位，复用与外溢并存。',
        analysis=dict(method_version='p4439-selector-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4439-selector-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','用已存原生响应比较每个对象的跨名称选择器与对其他物体的最坏响应，并查同物部位外溢。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','native-index.json','read-compact.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        index=read(src/'native-index.json')
        for name,meta in index['originals'].items():
            assert file_sha(src/name)==meta['sha256']
        with np.load(src/'read-compact.npz') as copy, np.load(src/'read.npz') as raw:
            assert set(copy.files)==set(raw.files)-{'final','b39'}
            assert all(np.array_equal(copy[k],raw[k]) for k in copy.files)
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
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','profile.json':'derived','outputs.npz':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
