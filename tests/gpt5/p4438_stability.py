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

"""CPU audit of saved score sensitivity and tie counting. No new model observations."""
import itertools
import numpy as np
from tools.provenance import provenance
from scipy.stats import rankdata


def review(q,src,f):
    rows=[json.loads(x) for x in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(x['case_id']==y['case_id'] for x,y in zip(rows,q['cases'],strict=True))
    prior=read(src/'conclusion.json')
    z=np.array([r['loo_projection'] for r in rows if 'loo_projection' in r]).reshape(13,6)
    order=rankdata(z,axis=1)
    assert all(len(np.unique(x))==6 for x in order)
    a=2*order.astype(np.int64)-7
    b=2*np.array(list(itertools.permutations(range(1,7))),dtype=np.int64)-7
    stats=abs(b@a.sum(0))
    n=int((stats>=stats[0]).sum())
    pooled=2*rankdata([r['proj'] for r in rows if 'proj' in r])-79
    scores=abs(np.tile(b,(1,13))@pooled.astype(np.int64))
    p=int((scores>=scores[0]).sum())
    step('integer permutation',1,2)
    check=[r for r in rows if r['phase']==4417 and r['rel_drift']==0 and r['unique_base'] and r['written']==r['original']]
    result={}
    for k in ['红','黄','绿','白','黑','黄绿白']:
        selected=[r for r in check if r['written'] in k]
        result[k]=dict(n=len(selected),**{arm:sum(r[arm]=='黑' for r in selected) for arm in ['a05','a10','a20','rand','neg']},
                       ties_a10=sum(r['a10']=='tie' for r in selected))
    for r in rows:
        print(json.dumps(dict(case_id=r['case_id'],text=r['text'],exact_base_correct=r in check,
              unique_black=r.get('a10')=='黑' if r['phase']==4417 else None),ensure_ascii=False),file=f)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/glm4-9b-chat-hf',seed=4438,tool='p4438_stability'),
        old_counts=[prior['order'][k]['tail'] for k in ('pooled_average_ties','loo_mean_within')],
        exact_counts=[p,n],total=720,exact_state_unchanged=sum(r.get('rel_drift')==0 for r in rows),
        base_correct=result,limitations='Post hoc. Zero stored state distance only. Does not certify fresh logits or transfer to persistent editing.')

def main():
    global OUT
    src=BASE/'p4438/review'
    OUT=BASE/'p4438'/'sensitivity'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='排除基线状态变化并以整数核对共同标签置换'
    crit='Post hoc sensitivity. Restrict original score crossings to correct rows whose saved last states match exactly. Recount pooled and within-entity exact permutation tails via integer dot products including all equality ties.'
    plan.update(title='P4438 '+title,objective=title,criteria=crit,
        hypothesis='基线状态差异足以解释全部变黑。',principle='限制到末态距离为零且旧基线唯一正确的行。',alternatives='施加全局方向造成其他颜色读出迁移。',
        analysis=dict(method_version='p4438-stable-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4438-stable-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用复核结果，消除跨次末态不同的混淆并精确计入秩和相同的排列。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl']:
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
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
