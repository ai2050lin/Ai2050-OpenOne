"""Color-direction audit with a local prediction recorded before the primary study completed."""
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

def win(x):
    return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
def cent(x):return x-x.mean(-1,keepdims=True)
def review(q,src,f):
    c=q['design']['colors'];g=q['cases'][::15];n=len(g)
    old=np.array([c.index(r['old']) for r in g]);new=np.array([c.index(r['new']) for r in g])
    s=np.array([r['split'] for r in g]);train=s=='disc'
    diag=np.eye(3,dtype=bool).flatten()
    y=np.where(diag[None],new[:,None],old[:,None])
    with np.load(src/'path.npz') as data:
        v=(data['unit_value'][:,0].astype(np.uint32)<<16).view(np.float32).reshape(n,24,1)
        z={k:data[k].astype(float) for k in ['replay','unit','fpbase','fpunit']}
        W=(data['column'][:,0].astype(np.uint32)<<16).view(np.float32)
        U=(data['U'][:4].astype(np.uint32)<<16).view(np.float32)
        G=(data['gamma'].astype(np.uint32)<<16).view(np.float32)
        assert (win(data['base'][:,:3,:4])==old[:,None]).all()
    step('decode',1,3)
    R=cent(np.eye(4)[0])
    J=cent(np.eye(4)[new])[:,None]
    P=cent((U*G)@W)
    report=dict(projection=P.tolist(),red_cos=float((-P@R)/np.linalg.norm(P)/np.linalg.norm(R)))
    maps={}
    for fp,b,k in [('bf','replay','unit'),('fp','fpbase','fpunit')]:
        r={}
        for l,name in [(15,'edit'),(6,'natural')]:
            x=z[b][:,l:l+9,:4];ko=z[k][:,l:l+9,:4]
            delta=cent(ko-x)
            Z=v[:,l:l+9];ones=np.ones_like(Z)
            basis={'zero':ones*0*R,'constant':ones*R,'red':Z*R,'written':Z*J,'column':-Z*P}
            if name=='edit':
                coeff={m:float((x0[train]*delta[train]).sum()/max(1e-10,(x0[train]**2).sum())) for m,x0 in basis.items()}
                report[fp+'_coef']=coeff
            r[name]={}
            for split in ['confirm','lock']:
                use=s==split
                tab={}
                no_red=use&(old!=0)&(new!=0)
                reduced=[win(arr[no_red,:,1:])+1 for arr in [x,ko]]
                for m,t in basis.items():
                    # All arm comparisons have identical additive-logit budgets. One coefficient for each nonzero model.
                    d=t*coeff[m]
                    forecast=win(x+d);adjusted=win(ko-d)
                    err=delta-d
                    tab[m]=dict(rmse=float(np.sqrt((err[use]**2).mean())),
                        match=float((forecast[use]==win(ko[use])).mean()),
                        off=int((adjusted[use][:,~diag]!=old[use,None]).sum()),
                        target=int((adjusted[use][:,diag]==new[use,None]).sum()),
                        j9=int((adjusted[use]==y[use]).all(1).sum()),
                        recovery=float((adjusted[use]==win(x[use])).mean()))
                    if m=='red':maps[fp+name]=np.stack([win(x),win(ko),forecast,adjusted])
                r[name][split]=dict(n=int(use.sum()),tab=tab,no_red=int(no_red.sum()),
                     changed_three=int((reduced[0]!=reduced[1]).sum()),nonpositive=int((Z[use]<=0).sum()))
        report[fp]=r
    step('evaluate',2,3)
    np.savez_compressed(OUT/'map.npz',**maps)
    for i,item in enumerate(g):
        print(json.dumps(dict(id=item['fid'],results={k:v[:,i].tolist() for k,v in maps.items()})),file=f)
    step('done',3,3)
    return report

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='readout' and tag=='q14'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4433'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='unit'
    sid=par['run_id']
    pred=BASE/'p4433'/'before-unit-result.json'
    title='仅用红色分差解释末层单元清零的效果'
    crit=('Retrospective after the per-hue audit. Calibrate on discovery BF16 or FP32 edited queries only. '
      'Predict changes in the four centered logits from a single positive red offset (constant or proportional to z611) vs a written-hue offset and no change. '
      'Separately assess prediction from baseline and output-only compensation of knockout. Compare in edited and natural groups. '
      'Report RMSE, match of decisions, error and joint counts. Check selectivity excluding red from the output comparison only when red is not in the input pair. '
      'Output compensation is not internal rescue or independent validation.')
    plan.update(title='P4433 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='若偏好红色可解释清零的主要作用，单个红色分数校正应比写入色校正更好预测分数变化。',
        principle='按原色和写入色分层，比较清零前后四个候选，旧题和新题独立报告。保留并列和三色外竞争。',
        alternatives='人工写入压低原色分差、读出词偏置、范数、角色位置和 BF16 舍入。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(local_prediction=read(pred),source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4433-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用已存分数和末层激活。用一个系数预测清零后行为，分开比较红色、写入色和无变化解释。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl',('path.npz' if mode=='readout' else 'scalar.npz')]:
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
