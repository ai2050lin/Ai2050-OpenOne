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

"""CPU audit of three exposed colour results. No new model observations."""
import itertools
import numpy as np
from tools.provenance import provenance
from scipy.stats import rankdata

def norms(x):
    return np.linalg.norm(x,axis=-1)

def unit(x):
    v=x-x.mean(axis=-1,keepdims=True)
    return v/norms(v)[...,None]

def spectral(src, rows):
    raw=read(src/'p4412_report_main.json')
    g=raw['per_sentence'][:104]
    assert all(r['kind']=='grid' and r['word']=='红橙黄绿蓝紫黑白'[i%8] for i,r in enumerate(g))
    with np.load(src/'p4412_states_glm.npz') as d:
        h=d['states'][-1,:104].reshape(13,8,-1)[:,:6]
    h=h-h.mean(1,keepdims=True)
    def pc(x):
        m=x.mean(0)
        return np.linalg.svd(m-m.mean(0),full_matrices=False)[2][0]
    anchor=pc(h)
    pred=(h.reshape(78,-1)@anchor).reshape(13,6)
    assert all(len(set(x))==6 for x in pred)
    labels=np.array(list(itertools.permutations(range(6))),float)
    def exact(scores):
        n=int((abs(scores)>=abs(scores[0])-1e-10).sum())
        return dict(abs_rho=abs(float(scores[0])),tail=n,total=len(scores),p=n/len(scores))
    old=lambda x: unit(x.ravel().astype(float).argsort().argsort())
    old_r=abs(float(old(pred)@old(np.tile(labels[0],13))))
    assert abs(old_r-raw['gates']['G_ORDER']['rho_abs'])<1e-5,old_r
    pooled=exact(unit(np.tile(labels,(1,13)))@unit(rankdata(pred)))
    loo=[]
    for i in range(13):
        axis=pc(np.delete(h,i,axis=0))
        # Align the line's polarity by geometry only, independent of spectral ordering.
        loo.append(h[i]@(axis if axis@anchor>=0 else -axis))
    rho=unit(rankdata(np.array(loo),axis=1))@unit(labels).T
    within=exact(rho.mean(0))
    orient=1 if rho[:,0].mean()>=0 else -1
    for i in range(104):
        rows[i].update(entity=g[i]['ent'],word=g[i]['word'])
        if i%8<6:rows[i].update(proj=float(pred[i//8,i%8]),loo_projection=float(loo[i//8][i%8]),loo_rho=float(rho[i//8,0]*orient))
    return dict(legacy_abs=old_r,pooled_average_ties=pooled,loo_mean_within=within,
                loo_same_sign=int((rho[:,0]*orient>0).sum()),loo_rho=(rho[:,0]*orient).tolist(),
                note='Two-sided, relabel six shared words together; alignment by unsigned full-grid PC for stability. Entity omission is diagnostic only, no unseen wording.')

def additive(src,old,rows):
    h=old.reshape(3,6,3,5,-1)
    def axis(k):
        m=h.mean(tuple(i for i in range(4) if i!=k))-h.mean((0,1,2,3))
        return (m[0]-m[1])/norms(m[0]-m[1])
    p,c=axis(2),axis(3)
    with np.load(src/'p4415_arms_states.npz') as d:
        b,x,y,j=[d[k] for k in ('base','p@1.0','c@1.0','joint_pc')]
    pred=(x@p-b@p)+(y@c-b@c)
    legacy=abs((j@p-b@p)+(j@c-b@c)-pred)/(abs(pred)+1e-12)
    assert abs(np.median(legacy)-read(src/'p4415_report_main.json')['gates']['G_ADD']['ratio'])<2e-5
    dx,dy,dj=[z.astype(float)-b for z in (x,y,j)]
    rem=dj-dx-dy
    values=dict(legacy=legacy,residual_over_sum=norms(rem)/(norms(dx)+norms(dy)),
                residual_over_net=norms(rem)/norms(dx+dy),
                part_residual=abs(rem@p)/abs(dx@p),color_residual=abs(rem@c)/abs(dy@c))
    for i in range(36):
        rows[273+i].update({k:float(v[i]) for k,v in values.items()})
    return {k:dict(median=float(np.median(v)),q90=float(np.quantile(v,.9)),maximum=float(max(v))) for k,v in values.items()}

def edit(src,old,rows):
    m=read(src/'p4417_raw_margins.json')
    with np.load(src/'p4417_raw_arms.npz') as d:
        drift=norms(d['base0']-old)/norms(old)
        shift=norms(d['st_a10']-d['base0'])
    col='红黄绿白黑'
    label=np.arange(270)%5
    assert all(r['text'].endswith(col[i%5]+'的。') for i,r in enumerate(rows[309:]))
    def best(a):
        x=np.array(m[a],float)
        assert x.shape==(270,5) and np.isfinite(x).all()
        return x.argmax(1),(x==x.max(1,keepdims=True)).sum(1)==1
    b,ub=best('m_base')
    base=(label==b)&ub
    result={}
    for i,r in enumerate(rows[309:]):
        r.update(written=col[label[i]],original=col[b[i]],unique_base=bool(ub[i]),rel_drift=float(drift[i]),shift_norm=float(shift[i]))
    for arm in ('a05','a10','a20','rand','neg'):
        a,u=best('margins_'+arm)
        means={}
        for k in range(5):
            take=base&(label==k)
            means[col[k]]=dict(base_correct=int(take.sum()),unique_black=int((take&u&(a==4)).sum()),
                stayed=int((take&u&(a==b)).sum()),tie=int((take&~u).sum()))
        other=base&(label>0)&(label<4)
        flip=(label==0)&(b==0)&(a==4)
        result[arm]=dict(original_flip=int(flip.sum()),by_word=means,
             other_n=int(other.sum()),other_black=int((other&u&(a==4)).sum()),
             other_changed=int((other&u&(a!=b)).sum()),other_tied=int((other&~u).sum()))
        for i,r in enumerate(rows[309:]):r[arm]=col[a[i]] if u[i] else 'tie'
    assert result['a10']['original_flip']==47
    return dict(arms=result,old_vs_recaptured_norm_drift_median=float(np.median(drift)),
                max_norm_drift=float(drift.max()),ties_base=int((~ub).sum()),note='Old m_base vs edited arms. Fresh base logits unavailable. Five alternatives. Every sentence receives the arm separately. Not a persistent single-target edit.')

def review(q,src,f):
    rows=[dict(r) for r in q['cases']]
    ref=BASE/'routine-work/run-0jj51apu'
    par=read(ref/'server-receipt.json')
    assert par['run_id']==q['reference']['run'] and par['manifest_sha256']==q['reference']['manifest'] and par['readback_verified']
    assert file_sha(ref/'states_glm.npz')==q['reference']['states']
    with np.load(ref/'states_glm.npz') as z:old=z['states'][-1,:270]
    step('spectral',1,4)
    one=spectral(src,rows)
    step('additive',2,4)
    two=additive(src,old,rows)
    step('edit',3,4)
    three=edit(src,old,rows)
    for r in rows:print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)
    step('done',4,4)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/glm4-9b-chat-hf',seed=4438,tool='p4438_review'),
                reference=q['reference'],limitations=q['limitations'],order=one,interactions=two,edit=three)

def main():
    global OUT
    src=BASE/'routine-work/run-kudjd6hp'
    OUT=BASE/'p4438'/'review'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='共享色序、双向加性与非目标颜色的实际变化'
    crit=('Exposed diagnostic only. Reproduce old rho, additivity and 47 flips. Two-sided exact shared 6! relabelling on average ranks (pooled and entity-omitted within-entity mean); p<=.05 descriptive only. '
          'Median L2 joint residual / sum of single L2 and / norm of sum. Do not transfer the old scalar gate. '
          'Among unambiguously baseline-correct yellow/green/white count unique flips to black per dose vs random and reverse. Any flip defeats absolute protection under a universal shift on these stored scores. Old baseline mismatch is a limitation.')
    plan.update(title='P4438 '+title,objective=title,criteria=crit,
        hypothesis='共享色序对标签置换稳定，标量可加性推广到整向量，对照颜色保持。',
        principle='复核三项历史数值，诊断零假设、投影口径及非目标分数。',
        alternatives='色词身份、共同刺激、投影抵消、全局读出偏置、跨次基线变化。',
        analysis=dict(method_version='p4438-review-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4438-review-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用归档的三个给色原件和 P4413，改查统一置换、向量残差与非目标原色保护。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl',*read(src/'questions.json')['inputs']]:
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
