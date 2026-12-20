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

"""CPU audit of exposed Qwen unaided colour targets and same-colour protection. No new model observations."""
import itertools
import numpy as np
from tools.provenance import provenance
from collections import Counter, defaultdict


def review(src,f):
    cfg=read(src/'protocol.json')['analysis']['selection']
    cols=cfg['colors']
    assert list(cols)=='black blue brown gray green orange pink purple red white yellow'.split()
    qs=[json.loads(r) for r in (src/'questions.jsonl').read_text(encoding='utf8').splitlines()]
    obs=[json.loads(r) for r in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    with np.load(src/'scan-raw.npz',allow_pickle=False) as z:
        x=z['scores'].astype(np.float64)
        top=z['top']
    arms=read(src/'arm-names.json')
    assert x.shape==(len(arms),390,11) and arms[0]=='base' and np.isfinite(x).all()
    step('identity',1,4)
    by=defaultdict(list)
    for i,(q,r) in enumerate(zip(qs,obs,strict=True)):
        assert q['case_id']==r['case_id'] and q['family_id']==r['family_id']
        assert np.max(abs(x[0,i]-r['base']['scores']))<=.000051 and top[0,i]==r['base']['top']
        assert q['expected']==cols[np.argmax(q['label'])]
        by[(q['source'],q['family_id'])].append(i)
    assert len(by)==195
    objects=[]
    for key,ids in sorted(by.items()):
        ids=sorted(ids,key=lambda i:qs[i]['frame'])
        assert [qs[i]['frame'] for i in ids]==[0,1]
        q=qs[ids[0]]
        assert all(q[k]==qs[ids[1]][k] for k in ('expected','noun','label','lexical','group'))
        k=cols.index(q['expected'])
        scores=x[0,ids]
        gap=scores[:,k,None]-scores
        win=(np.delete(gap,k,axis=1)>0).all(axis=1)
        free=[int(t) in cfg['choices'][k] for t in top[0,ids]]
        mode=np.array(q['label'])
        clean=bool(q['source']=='CoDa' and q['group']=='Single' and not q['lexical'] and (mode==mode.max()).sum()==1)
        tag='exclude'
        if clean and win.all():tag='candidate'
        if tag=='candidate' and all(free):tag='strict'
        def keep(arm):
            z=x[arms.index(arm),ids]
            return bool((z[:,k]>np.delete(z,k,axis=1).max(1)).all())
        record=dict(family=key[1],source=key[0],noun=q['noun'],split=q['split'],cases=[qs[i]['case_id'] for i in ids],
            label=q['expected'],human_share=float(mode[k]),clean=clean,expected_wins=win.tolist(),
            full_vocab_first_token_matches=free,status=tag,gaps=gap.tolist(),
            retained={a:keep(a) for a in ['cut@40','rnd1@40','rnd2@40','res@28','res@29','res@32']})
        objects.append(record)
        for i in ids:print(json.dumps(dict(case_id=qs[i]['case_id'],object=key[1],status=tag),ensure_ascii=False),file=f)
    save(OUT/'objects.json',dict(colors=cols,objects=objects,scope='Exposed development inventory only. Not confirmed knowledge.'))
    step('objects',2,4)
    counts={}
    with (OUT/'guards.jsonl').open('w',encoding='utf8') as g:
        for group in ['candidate_or_strict','strict']:
            pool=[r for r in objects if r['status']!='exclude' and (group!='strict' or r['status']=='strict')]
            pairs=separable=both=neither=0
            used=set()
            for a,b in itertools.combinations(pool,2):
                if a['label']!=b['label'] or a['noun'].casefold()==b['noun'].casefold():continue
                pairs+=1
                used.update([a['family'],b['family']])
                for j,col in enumerate(cols):
                    if col==a['label']:continue
                    ga,gb=[np.array(r['gaps'])[:,j] for r in (a,b)]
                    # Increase only the new colour score by the same amount in every query.
                    ab=bool(max(ga)<min(gb))
                    ba=bool(max(gb)<min(ga))
                    separable+=int(ab)+int(ba)
                    both+=int(ab and ba)
                    neither+=int(not ab and not ba)
                    print(json.dumps(dict(pool=group,old=a['label'],new=col,A=a['family'],B=b['family'],
                          A_range=[float(min(ga)),float(max(ga))],B_range=[float(min(gb)),float(max(gb))],
                          global_A_only=ab,global_B_only=ba),ensure_ascii=False),file=g)
            assert both==0 and pairs*10==neither+separable
            counts[group]=dict(objects=len(pool),labels=dict(Counter(r['label'] for r in pool)),
                both_correct_after={a:sum(r['retained'][a] for r in pool) for a in objects[0]['retained']},
                paired_objects=len(used),pairs=pairs,unordered_pairs_times_new=pairs*10,one_way_possible=separable,
                neither=neither,both_possible=both)
    step('guards',3,4)
    return dict(provenance=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4438,tool='p4438_guards'),
            total=len(objects),clean=sum(o['clean'] for o in objects),pools=counts,
            limitations='All exposed. Strict = both expected score group and full-vocabulary first token in group in both frames, not free generation. Nested pools. Same-colour pair counts share objects. Score bias feasibility is an algebraic upper bound with knowledge of test margins; not a real edit. Retention under cuts conditional on correct preselection. No new model forward.')

def main():
    global OUT
    src=BASE/'routine-work/run-zun81ecs'
    OUT=BASE/'p4438'/'guards'
    check_write(OUT,40*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    sid=par['run_id']
    title='无给色物名的双问稳定性与同色双向保护材料'
    crit=('Exposed inventory. Group by CoDa ID, Single nonlexical unique human mode. Require both frames strict 11-class win; stricter nested pool also requires full-vocab first token in expected list. '
          'All distinct same-colour object pairs x 10 new colours. A-only possible by uniform new-score increase iff max gap A < min gap B. Require both directions as a guard against this baseline. Report conditional retention after archived cut, controls and single rescues separately.')
    plan.update(title='P4438 '+title,objective=title,criteria=crit,
        hypothesis='无给色旧题存在同色稳定对象，单向成功可能来自统一调分。',
        principle='按物义成对筛选基线，逐对枚举全局偏置可行区间，核对直接取名通路的必要性线索。',
        alternatives='只答中一道题、词形给色、候选内赢家与全词表不同、广谱输出变化。',
        analysis=dict(method_version='p4438-guards-v1',code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[1]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4438-guards-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','按双问全词表稳定性形成同色保护对照，逐对测算全局调分能骗过的单向题并标明曝光。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode="analysis_only"))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.jsonl',OUT/'questions.jsonl')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.jsonl','conclusion.json','case_results.jsonl','arm-names.json','scan-raw.npz']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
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
        roles={'protocol.json':'protocol','questions.jsonl':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','objects.json':'derived','guards.jsonl':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report.get('lock',report),ensure_ascii=False)[:8000])
        save(OUT/'server-receipt.json',receipt)
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
