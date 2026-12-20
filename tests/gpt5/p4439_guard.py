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

from collections import Counter, defaultdict
from tools.provenance import provenance
def transfer(prev,new,ok,strata):
    assert len(ok)==len(prev)
    tab=np.zeros((2,2),int)
    groups=defaultdict(list)
    for i in np.where(ok)[0]:
        tab[int(prev[i]),int(new[i])]+=1
        groups[strata[i]].append(i)
    obs=int(tab[1,1])
    rng=np.random.default_rng(44391)
    null=np.zeros(20000,int)
    movable=0
    for sg in groups.values():
        count=int(prev[sg].sum())
        y=int(new[sg].sum())
        if 0<count<len(sg) and 0<y<len(sg):movable+=len(sg)
        null+=rng.hypergeometric(count,len(sg)-count,y,len(null))
    return dict(tab=tab.tolist(),n=int(tab.sum()),n_variable=movable,overlap=obs,
                expected=float(null.mean()),p_enrichment=float((1+(null>=obs).sum())/(len(null)+1)))

def review(src,f):
    q=read(src/'questions.json')
    cfg=q['design'];rows=q['cases'][:344];n=86
    assert cfg['stage']=='main' and cfg['size']==n and cfg['frames']==2
    ref=read(src/'conclusion.json')
    assert ref['primary_valid']
    with np.load(src/'primary.npz') as z:s=z['scores'][:,:344,:].astype(float)
    y=np.array([r['gold'] for r in rows])
    names=rows[::4]
    flags=np.array([r['old_fail'] for r in names],bool)
    assert flags.sum()==41 and len(set(r['fid'] for r in names))==86
    for a,r in enumerate(names):
        assert [(v['fid'],v['language'],v['frame']) for v in rows[4*a:4*a+4]]==[(r['fid'],l,t) for l in ['en','zh'] for t in (0,1)]
    h=s[:,:,:11]
    g=(h==h.max(-1,keepdims=True)).sum(-1)==1
    gw=(h.argmax(-1)==y)&g
    choices=cfg['choices']
    tokens=s[:,:,11].astype(int)
    unique=s[:,:,13]>s[:,:,14]
    anycol=np.isin(tokens,sum(choices,[]))&unique
    good=unique&np.array([[i in choices[t] for i,t in zip(r,y)] for r in tokens])
    arms=ref['order']
    def paired(b):
        return dict(zip(arms,b.reshape(len(arms),n,2,2).all(-1)))
    a=paired(good);co=paired(anycol);gr=paired(gw)
    ok=a['full']&a['sham']
    lost=ok&~a['cut']
    result={}
    for j,l in enumerate(('en','zh')):
        assert all(int(a[k][:,j].sum())==v for k,v in ref['by_language'][l]['top'].items())
        strata=[(r['gold'],len(r['span'])) for r in rows[2*j::4]]
        result[l]=dict(by_arm={k:dict(colours=int(co[k][:,j].sum()),top=int(a[k][:,j].sum()),
            group=int(gr[k][:,j].sum())) for k in arms},
            old_loss_transfer=transfer(flags,~a['cut'][:,j],ok[:,j],strata),
            lost=int(lost[:,j].sum()),still_two_colours=int((lost[:,j]&co['cut'][:,j]).sum()),
            group_miss=int((lost[:,j]&~gr['cut'][:,j]).sum()))
    step('transfer',1,3)
    profile=read(BASE/'p4439/bounds/profile.json')['selectors']['heads86']
    old={(v['A'],v['B'],v['new']) for v in (json.loads(line) for line in
         (BASE/'p4439/material/hard.jsonl').read_text(encoding='utf8').splitlines())}
    assert len(old)==1576 and len(profile)==86
    elig=(ok&gr['full']&gr['sham']).all(-1)
    for i,r in enumerate(names):
        assert profile[i]['target']==r['noun']
        print(json.dumps(dict(fid=r['fid'],noun=r['noun'],eligible=bool(elig[i]),old_loss=bool(flags[i]),
              new_loss=lost[i].tolist(),cut_two_colours=co['cut'][i].tolist(),
              cut_group=gr['cut'][i].tolist(),selector_fixed=profile[i]['fixed'])),file=f)
    step('primary',2,3)
    colors=cfg['colors'];count=Counter();pairs=defaultdict(set);objects=defaultdict(set)
    with (OUT/'pairs.jsonl').open('w',encoding='utf8') as out:
        for i,r in enumerate(names):
            for j,t in enumerate(names[:i]):
                if not (elig[i] and elig[j] and r['gold']==t['gold']):continue
                c=r['gold']
                for k,col in enumerate(colors):
                    if k==c:continue
                    spans=[]
                    for u in (i,j):
                        v=h[0,4*u:4*u+4]
                        gap=v[:,c]-v[:,k]
                        spans.append([float(gap.min()),float(gap.max())])
                    assert min(x[0] for x in spans)>0
                    A,B=r['fid'],t['fid']
                    prior=(A,B,col) in old or (B,A,col) in old
                    hard=spans[0][1]>=spans[1][0] and spans[1][1]>=spans[0][0]
                    target=profile[i]['fixed'] and profile[j]['fixed']
                    flags_now=dict(eligible=True,old_hard=prior,new_hard=hard,joint=hard and prior,
                        joint_fixed=prior and hard and target)
                    for tag,include in flags_now.items():
                        if include:
                            pairs[tag].add((A,B));count[tag]+=1;objects[tag].update((A,B))
                    print(json.dumps(dict(A=A,B=B,nouns=[r['noun'],t['noun']],old=colors[c],new=col,
                        margins=spans,both_fixed=target,**flags_now)),file=out)
    step('pairs',3,3)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4439,tool='p4439_guard'),
        per_language=result,all_four_eligible=int(elig.sum()),challenges={k:dict(objects=len(objects[k]),
        pairs=len(pairs[k]),conditions=count[k]) for k in count},
        limits='Development diagnostics. A noncolour or a tie can coexist with a wrong colour on another frame. Hard is defined by the 11 group scores, not full-vocab generation. Fixed is a diagnostic readout only. Related pairs share objects; no power claim or edit efficacy.')
def main():
    global OUT
    src=BASE/'routine-work'/sys.argv[2]
    OUT=BASE/'p4439'/'guards'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='首词失色分解与同色双向保护的开发条件'
    crit=('Exploratory. Assess v2 transfer of P3771 old losses within colour and noun-token count. Split each loss from full+sham into wrong colour vs outside 11 choices or ties. Global-bias challenge: all four prompts clean full+sham top and group. For each same-colour pair compare 10 alternatives and require intersecting full-score margins so neither can be selectively flipped by adding one constant to the new colour. Cross-tabulate both objects with frozen heads86 selector including all parts as negatives. Reused IDs, no edits.')
    parents={}
    for folder,name in [('material','hard.jsonl'),('bounds','profile.json')]:
        base=BASE/'p4439'/folder
        rec=read(base/'server-receipt.json')
        assert rec['readback_verified'] and rec['archive_state']=='server_verified'
        parents[folder]=dict(run=rec['run_id'],file=name,sha=next(x['sha256'] for x in rec['artifacts'] if x['name']==name))
    plan.update(title='P4439 '+title,objective=title,criteria=crit,
        hypothesis='阻断物名读取后损失来自其他颜色获胜，或仅为回答格式改变。',principle='分离首词格式、相对色偏及固定阈值读出，不推断权重编辑。',alternatives='同一部位短语复现、校准偏差或词面竞争。',
        analysis=dict(method_version='p4439-guards-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(parents=parents,source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4439-guards-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','检查旧失色预测并建立在新旧问法均排除统一调分的同色双向测试集。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl','primary.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        for k,p in parents.items():
            assert file_sha(BASE/'p4439'/k/p['file'])==p['sha']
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
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','pairs.jsonl':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
