"""Descriptive two-hop role error partition and all-head maps."""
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

def review(q,src,f):
    rows=q['cases'];cfg=q['design'];C=cfg['colors'];mode=cfg['stage']
    rec=[json.loads(line) for line in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(x['case_id']==y['case_id'] for x,y in zip(rows,rec,strict=True))
    z=[r for r in rows if r['key']=='I' and r['role']==0] if mode=='plain' else [r for r in rows if r['program']=='ST' and r['role']==0 and r.get('arm','right')=='right']
    n=len(z);group={r['family_id']:i for i,r in enumerate(z)}
    assert len(group)==n
    if mode=='chain':arms=cfg['arms']
    elif mode=='note':arms=['right','wrong','stale','blank','own']
    else:arms=['bare']
    # Axes: scenario, arm, order, dependency (first only, last only, both).
    shape=(n,len(arms),2,3)
    hit=np.full(shape,-1,int);route=hit.copy();mis=hit.copy();used=hit.copy()
    margin=np.full(shape,np.nan);out=np.full(shape,'?',dtype='U1')
    eligible=np.ones(n,dtype=bool)
    arows=[];atype=[];target=[];code=[]
    for i,r in enumerate(rows):
        program=r['program']
        if mode=='note' and r['arm'] in ('noop','notice'):continue
        ix=group[r['family_id']];row=rec[i]
        values=row['pred'] if mode=='chain' else [row['pred']]
        if program in ('S','T'):
            eligible[ix]&=values[0]==C.index(r['answer'])
        if program not in ('ST','TS'):continue
        if mode=='note':
            for op,orig in zip(['S','T'],r['prior'][1:3]):
                eligible[ix]&=orig==''.join(r['init'][d] for d in ([1,0,2] if op=='S' else [0,2,1]))
        # Backward tracking from the question through the last command, then the first.
        perm={'S':[1,0,2],'T':[0,2,1]};j=r['role']
        b=perm[program[1]][j];a=perm[program[0]][b]
        assert r['answer']==r['init'][a]
        typ=0 if b==j else (1 if a==b else 2)
        k=int(program=='TS')
        if mode=='plain':
            arows.append(i);atype.append(typ);target.append(a);code.append(ix)
        for t,p in enumerate(values):
            u=arms.index(r['arm']) if mode=='note' else t
            pos=(ix,u,k,typ)
            assert hit[pos]<0
            gold=C.index(r['answer'])
            hit[pos]=int(p==gold);mis[pos]=int(p==C.index(r['init'][b]))
            out[pos]=C[p] if p>=0 else '?';used[pos]=j
            if mode=='chain':
                m=row['margin'][u]
            else:
                values4=row['scores'][:4];m=values4[gold]-max(v for d,v in enumerate(values4) if d!=gold)
                if mode=='plain':route[pos]=int(row['source']==a)
                else:route[pos]=int(row['head']==b+3)
            margin[pos]=m
    assert np.isfinite(margin).all() and (hit>=0).all()
    step('trace',1,3)
    maps={}
    if mode=='plain':
        att=np.load(src/'attention.npz')['logp']
        assert att.shape[1]==len(rows)
        choice=att[:,arows].argmax(-1)
        match=choice==np.asarray(target)[None,:,None]
        for s in ('confirm','lock'):
            for h in range(3):
                take=np.asarray([typ==h and z[v]['split']==s for typ,v in zip(atype,code)])
                maps[s+str(h)]=match[:,take].mean(1).astype('f4')
    if mode=='chain':
        with np.load(src/'query.npz') as data:
            assert z[int(data['anchor_group'])]['family_id']=='d12c0v0'
            # Retain every residual coordinate in native order for the two queries requiring both swaps.
            x=(data['fields'][:,:,[2,3],:].astype(np.uint32)<<16).view(np.float32)
            assert x.shape==(40,10,2,5120) and np.isfinite(x).all()
            rms=np.sqrt(np.mean(x*x,axis=-1,keepdims=True))
            scaled=x/rms
            def subtract(a):return a-a[:,0:1]
            np.savez_compressed(OUT/'example.npz',raw=x,diff=subtract(x),unit_rms_diff=subtract(scaled))
        with np.load(src/'effects.npz') as data:
            att=data['attention']
            for k,idx in enumerate([2,0]):
                true_source=0 if k==0 else 2
                for arm,col in [('base',0),('compose',3),('reverse',6)]:
                    route[:,arms.index(arm),k,2]=(att[:,6+3*k+idx,col:col+3].argmax(1)==true_source)
    np.savez_compressed(OUT/'map.npz',hit=hit,route=route,source=used,margin=margin,out=out,eligible=eligible,**maps)
    step('summary',2,3)
    def back(scenario):
        result={}
        for i,arm in enumerate(arms):
            result[arm]=[''.join(out[scenario,i,j,np.argsort(used[scenario,i,j])]) for j in (0,1)]
        return result
    report=dict(by=['only_first','only_last','both'],stage=mode)
    if mode=='chain':
        report['flower_rms']={key:np.sqrt(np.mean(value**2,axis=-1)).tolist()
            for key,value in [('diff',subtract(x)),('scaled',subtract(scaled))]}
    g=np.array([r['g'] for r in z]);tr=np.array([r['j'] for r in z]);spl=np.array([r['split'] for r in z])
    for s in dict.fromkeys(spl):
        keep=spl==s
        boot=hierarchical(g[keep],tr[keep]);tab={}
        for i,arm in enumerate(arms):
            h=hit[keep,i];conditional=hit[keep&eligible,i]
            diff=h[:,:,2].mean(1)-h[:,:,:2].mean((1,2))
            strings=out[keep,i]
            valid_set=(np.sort(strings,axis=-1)==np.sort(np.asarray([list(r['init']) for r in z])[keep],axis=-1)[:,None,:]).all(-1)
            same=(strings==strings[:,:,:1]).all(-1)&(strings[:,:,0]!='?')
            tab[arm]=dict(hit=h.sum((0,1)).tolist(),n=2*len(h),role_accuracy=h.mean((0,1)).tolist(),
                 valid_permutation=int(valid_set.sum()),all_same=int(same.sum()),order_with_ties=int((strings=='?').any(-1).sum()),
                 role_margin=margin[keep,i].mean((0,1)).tolist(),
                 gap=[float(diff.mean()),*np.quantile(boot(diff),[.025,.975]).tolist()],
                 conditional=conditional.sum((0,1)).tolist(),valid=2*len(conditional),
                 source=[float(v) if v>=0 else None for v in route[keep,i].mean((0,1))],
                 carry_as_last=int(mis[keep,i,:,2].sum()),six=int(h.all((1,2)).sum()))
        report[str(s)]=tab
    for i,r in enumerate(z):
        row=dict(family=r['family_id'],eligible=bool(eligible[i]),names=r['names'],init=r['init'],predictions=back(i))
        if r['family_id']=='d12c0v0':report['flower']=row
        print(json.dumps(row,ensure_ascii=False),file=f)
    step('done',3,3)
    return report
def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode in ('plain','note','chain')
    src=BASE/'routine-work'/run
    OUT=BASE/'p4432'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']==mode
    sid=par['run_id']
    title='逐问复核跨两次交换的颜色接续 '+mode
    crit=('Retrospective on opened programs ST and TS. Track each query backwards. Partition by requiring the first step only, '
        'second step only or both swaps. Compare strict four-way accuracy, wrong source, logit margin, preselected head, '
        'and layer-by-head source accuracy where available. Conditional on both primitive steps only as a secondary readout. '
        'Ties incorrect. Prioritize paired carry minus the average of the other two roles; paired domain then triple bootstrap. '
        'Count complete predicted color permutations, constant answers and tied orders per arm. '
        'No inference of independent confirmation. Preserve one complete flower example and failures.')
    if mode=='chain':
        crit+=' Store block-wise native query differences against base and differences after per-state unit RMS scaling for the two carry questions of d12c0v0. Keep all coordinates in index order.'
    plan.update(title='P4432 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='第二次交换必须使用第一次结果的提问比其他同场提问更难。',
        principle='按每个问题回溯实际需要的交换次数，用相同场景看两步均必需与单步即可两组。仅复用已归档的真实记录。',
        alternatives='被指向的槽位、花色和叙述次序、查询词频与答案文本、标记词或第一步本身失败。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4432-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','六问失败后补查真正需要两步的单问与另外两问，拆分错误来源，复用原始记录，回顾性诊断。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','query.npz','effects.npz' if mode=='chain' else 'attention.npz','case_results.jsonl']:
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
