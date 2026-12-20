"""Post-hoc classification of failures by exact permutation of initial colors."""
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
    n=len(rows)//42;V='红黄绿黑'
    p=np.array([x['winner'] for x in a]).reshape(n,2,7,3)
    with np.load(src/'relay.npz') as d:
        logits=d['score'][:,:4].reshape(n,2,7,3,4)
        head=d['qk'].reshape(n,2,7,3,3).argmax(-1)
    assert np.array_equal(p,np.where((logits==logits.max(-1,keepdims=True)).sum(-1)==1,logits.argmax(-1),-1))
    step('aligned',1,3)
    g=rows[::21]
    init=np.array([[V.index(v) for v in r['init']] for r in g]).reshape(n,2,3)
    mid=np.array([[V.index(v) for v in r['mid']] for r in g]).reshape(n,2,3)
    ref=np.array([x['gold'] for x in rows]).reshape(p.shape)[:,:,0]
    last=np.array([x['wrong'] for x in rows]).reshape(p.shape)[:,:,0]
    assert (ref!=init).all()
    target=np.stack([init,mid,last,ref,ref[:,::-1],init[:,:,::-1]],2)
    assert all(len(set(map(tuple,w)))==6 for w in target.reshape(-1,6,3))
    which=(p[:,:,:,None]==target[:,:,None]).all(-1)
    label=np.where(which.any(-1),which.argmax(-1),6)
    # Compare identity of the queried source in the new record versus applying the second step.
    hread=np.take_along_axis(mid[:,:,None,:],head,-1)
    split=np.array([r['split'] for r in rows[::42]])
    report={};names=['initial','first','last','correct','opposite','outer','other']
    for i,r in enumerate(rows[::42]):
        print(json.dumps(dict(fid=r['fid'],initial=r['init'],predicted_state=label[i].tolist(),source=head[i].tolist())),file=f)
    step('labels',2,3)
    for s in ['disc','confirm','lock']:
        use=split==s;tab={}
        for k,arm in enumerate(cfg['arms']):
            h=label[use,:,k]
            tab[arm]={key:int((h==j).sum()) for j,key in enumerate(names)}
            tab[arm].update(n=int(h.size),both_first=int((h==1).all(1).sum()))
            if arm in ('fresh','right','cut_late','cut_early'):
                tab[arm].update(first_head=int((hread[use,:,k]==mid[use]).all(-1).sum()),
                     correct_head=int((hread[use,:,k]==ref[use]).all(-1).sum()))
        report[s]=tab
    np.savez_compressed(OUT/'map.npz',label=label,head=head,states=target)
    step('done',3,3)
    return report

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='perm' and tag=='q14'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4434'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='relay'
    sid=par['run_id']
    title='遮挡之后的答案落在哪一步'
    crit=('Exposed material. Classify strict triples by six permutations or not a permutation. Compare source argmax with first-state lookup '
          'and second-step solution. Post-hoc diagnostic, no additional confirmation claim.')
    plan.update(title='P4434 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='晚遮挡后仍有整套初色，可能整组停在第一步。',
        principle='按六种排列互斥计数，对照问句末固定头的三个源选择。',
        alternatives='先前位置读出、次序混淆、重复、并列和掩码诱发分布偏移。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4434-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用归档的答题和选位数据，把晚遮挡的整组失败按每种排列拆开，并核对固定头的来源。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','relay.npz']:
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
