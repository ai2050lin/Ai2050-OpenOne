"""Retrospective diagnostic on existing four-colour intervention results. Does the comparison know the old colour?"""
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
    R=q['cases']
    rec=[json.loads(l) for l in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(a['case_id']==b['case_id'] for a,b in zip(R,rec,strict=True))
    C=q['design']['colors']
    n=len(R)//2; ii=np.arange(n)
    def logits(k):return np.array([r['scores'][k] for r in rec]).reshape(n,2,4)
    x=logits('base')
    # Input to the heuristic: edit instruction, text colours in mention order and same source cue as write4.
    new=np.array([C.index(r['edit']) for r in R[1::2]])
    cue=np.array([int(r['path'][5]) for r in rec[1::2]])
    seen=np.array([[C.index(c) for c in re.findall('「([红黄绿黑])」',r['context'])] for r in R[1::2]])
    chosen=seen[ii,cue]
    train=np.array([r['split']=='confirm' for r in R[1::2]])
    assert train.sum()==160 and (~train).sum()==96
    old=np.array([C.index(r['answer']) for r in R[1::2]])
    protect=np.array([C.index(r['answer']) for r in R[::2]])
    assert ((old!=protect)&(old!=new)&(new!=protect)).all()
    def hit(z,kind):
        return (z.argmax(1)==kind)&((z==z.max(1,keepdims=True)).sum(1)==1)
    assert (hit(x[:,0],protect)&hit(x[:,1],old)).all()
    def evaluate(z):
        flip=hit(z[:,1],new); keep=hit(z[:,0],protect)
        return np.column_stack((flip,keep,flip&keep))
    results={}; per={}; curve={}
    doses=[1,2,4,6,8,10,12,16,20,24,32]
    for name in ['cue','new_only','oracle']:
        hist=[]
        for d in doses:
            y=x.copy()
            if name!='new_only':
                y[ii,:,new]+=d/2
                y[ii,:,old if name=='oracle' else chosen]-=d/2
            else:y[ii,:,new]+=d
            if name=='oracle': assert np.allclose(y,logits('bias'+str(d)),atol=1e-7,rtol=0.)
            hist.append(evaluate(y))
        best=int(np.argmax([s[train,2].sum() for s in hist]))
        results[name]=dict(dose=doses[best],confirm=hist[best][train].sum(0).tolist(),
                           lock=hist[best][~train].sum(0).tolist())
        curve[name]=np.stack([h.sum(0) for h in hist]).tolist()
        per[name]=hist[best]
    # Necessary and sufficient strict inequalities when old and protected colours are distinct.
    rivals=x[:,1].copy();rivals[ii,old]=-np.inf;rivals[ii,new]=-np.inf
    lo=np.maximum(x[ii,1,old]-x[ii,1,new],2*(rivals.max(1)-x[ii,1,new]))
    hi=2*(x[ii,0,protect]-x[ii,0,new])
    for d in doses:
        assert np.array_equal((lo<d)&(hi>d),evaluate(logits('bias'+str(d)))[:,2])
    # What changed when zeroing the actual scalar, apart from the four-way winner?
    atom=np.array([r['atom'] for r in rec])
    w=q['design']['selection']['candidate']['down_weight']
    assert np.allclose(w*atom[:,0],atom[:,3])
    obs=atom[:,1]-atom[:,2]
    scalar=logits('scalar')-x
    before=x[ii,1,new]-x[ii,1,old]
    after=logits('write4')
    delta=(after[ii,1,new]-after[ii,1,old])-before
    gap=x[ii,1].max(1)-x[ii,1,new]
    for i in range(n):
        print(json.dumps(dict(case_id=R[2*i]['case_id'][:-2],lo=float(lo[i]),hi=float(hi[i]),
            chosen=int(chosen[i]),write_gain=float(delta[i]),target_deficit=float(gap[i]),
            success={k:h[i].tolist() for k,h in per.items()})),file=f)
    return dict(n=n,doses=doses,columns=['flip','keep','joint'],confirm_then_lock=results,curve=curve,
        oracle_interval_nonempty=int((hi>lo).sum()),median_lo=float(np.median(lo)),median_hi=float(np.median(hi)),
        median_gap=float(np.median(gap)),write_gain_quantiles=np.quantile(delta,[.25,.5,.75]).tolist(),
        cue_correct=int((chosen==old).sum()),scalar_linf=float(np.abs(scalar).max()),
        scalar_any_logit_change=int(np.any(scalar!=0,axis=-1).sum()),scalar_coord_change=int((obs!=0).sum()),
        scalar_term_abs=float(np.abs(atom[:,3]).mean()),scalar_rounding_abs=float(np.abs(obs-atom[:,3]).mean()),
        note='Previously opened. Same selector and new token, identical four-way boost for both questions. Not knowledge editing. Confirm-only calibration, lock descriptive.')

def matched(q,src,f):
    from collections import defaultdict,Counter
    groups=defaultdict(dict)
    records=[json.loads(l) for l in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    for r,line in zip(q['cases'],records,strict=True):
        assert r['case_id']==line['case_id'] and r['answer']==line['answer']
        key=(r['entity'],r['pair'],r['swap'],r['order'])
        pred=line['pred'] if line['logits'].count(max(line['logits']))==1 else None
        groups[key].setdefault(r['split'],[]).append((r['role'],r['answer'],pred,r['case_id']))
    assert len(groups)==384
    report={}
    for a,b in [('negate','exchange'),('two','relabel'),('alias','chain'),('plain','update')]:
        counts=Counter()
        for key,table in groups.items():
            x,y=table[a],table[b]
            assert [r[0] for r in x]==[r[0] for r in y]==[0,1]
            ax,ay,px,py=[[r[j] for r in row] for j in (1,2) for row in (x,y)]
            if a in ('negate','two'):assert ax==ay[::-1]
            if a=='alias':assert ax==ay
            if a=='plain':assert ax[0]==ay[0] and ax[1]!=ay[1]
            hits=dict(first=px==ax,second=py==ay,both=px==ax and py==ay,
                      first_reversed=px==ax[::-1],second_reversed=py==ay[::-1],
                      same_winners=px==py and None not in px,
                      always_reversed_first=px==py==ax[::-1],
                      ties=None in px+py)
            counts.update(hits)
            print(json.dumps(dict(case_id=x[0][3],comparison=[a,b],key=key,answer=[ax,ay],prediction=[px,py],**hits),
                             ensure_ascii=False),file=f)
        report[a+'_'+b]=dict(counts)
    return dict(contexts=len(groups),paired=report,scope='exposed exploratory diagnostics, strict unique four-way, first and second by paired task')

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode in ('bias','matched')
    src=BASE/'routine-work'/run
    OUT=BASE/'p4429'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    pair=mode=='matched'
    assert plan['analysis']['selection']['parameters']['stage']==('stress' if pair else 'mechanism')
    sid=par['run_id']
    title='对称偏置拆分，旧色来自真值、同一寻址提示或完全不给。标量效应复核'
    crit='Retrospective only. Earlier data opened. Doses 1,2,4,6,8,10,12,16,20,24,32. Choose smallest maximum joint on confirm then evaluate lock once descriptively. Same cue old token vs new only vs oracle. Verify exact inequality for all doses. Count scalar logit changes.'
    if pair:
        title='双物体换牌和交换否定的逐组反例'
        crit='Descriptive paired only. Exposed GLM creates question. For fixed entity,colour pair,swap,order count all 4 correct, same predictions, always reversed relative to first, ties fail. Include alias/chain and plain/update.'
    plan.update(title='P4429 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='相同事实配不同操作时两问应同步遵守新规则。' if pair else '单头已能寻址，缺口可能在写入剂量或方向。',
        principle='同一物名及颜色归属逐组核对，仅复用已归档行为记录。' if pair else '复用已归档同一批单头记录和四色分数。两问相同偏置。无模型重跑。',
        alternatives='固定反答、近因或同答偏好、代号词形与句式影响。' if pair else '真值侧信道、强度不一致、BF16舍入或有利的颜色间隔。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4429-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','未换牌比换牌低，新增配对同时成功率与固定反答的检查，不挑新材料。' if pair else '检查对照读到真值的影响，直接比较同线索旧色和无旧色，仅复用自己的单次采集，历史结果保持原状。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','query.npz' if pair else 'mechanism.npz','case_results.jsonl']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        q=read(OUT/'questions.json')
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=(matched if pair else review)(q,src,f)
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
        receipt=client.submit(rid,manifest,status,json.dumps(report,ensure_ascii=False))
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
