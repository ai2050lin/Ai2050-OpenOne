"""Exploratory single-step and paired permutations."""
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
    from collections import defaultdict,Counter
    cases=q['cases']
    rec=[json.loads(s) for s in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    groups=defaultdict(lambda:defaultdict(list))
    ref={}
    for r,v in zip(cases,rec,strict=True):
        assert r['case_id']==v['case_id']
        if r['task'] not in ('triple','part'):continue
        key=r['family_id'];ref[key]=r
        groups[key][r['program']].append(v['pred'])
    C=q['design']['colors']
    def sequence(v):return ''.join(C[int(x)] if x>=0 else '?' for x in v)
    res=defaultdict(Counter)
    examples={}
    for fid,values in groups.items():
        r=ref[fid];sp=r['split'];kind=r['task'];init=r['init']
        v={k:sequence(value) for k,value in values.items()}
        def swap(x,k):
            j='ST'.index(k)
            y=list(x);y[j],y[j+1]=y[j+1],y[j]
            return ''.join(y)
        if kind=='triple':
            ok=v['']==init and v['S']==swap(init,'S') and v['T']==swap(init,'T')
            codes=['SS','TT','ST','TS']
        else:
            ok=v['']==init and v['A']==r['new']+init[1] and v['B']==init[0]+r['new']
            codes=['AS','BS']
        labels={}
        for code in codes:
            if kind=='part':
                a=r['new']+init[1] if code[0]=='A' else init[0]+r['new']
                pools={'correct':a[::-1],'edit_only':a,'unchanged':init,'both':r['new']*2}
            else:
                a,b=code
                pools={'correct':swap(swap(init,a),b)}
                if a==b:pools['one_swap']=swap(init,a)
                else:pools.update(first=swap(init,a),last=swap(init,b),unchanged=init,reverse=swap(swap(init,b),a))
            assert len(set(pools.values()))==len(pools)
            pred=v[code]
            label=next((k for k,item in pools.items() if item==pred),'tie' if '?' in pred else
                       'other_permutation' if sorted(pred)==sorted(init) else 'invalid')
            labels[code]=label
            for group in [sp,'d'+str(r['g'])]:
                for prefix in (['all','valid'] if ok else ['all']):
                    res['_'.join([group,prefix,code])][label]+=1
        if r['g']==7 and r['i']==0 and not r['order']:
            examples[kind]=dict(e=r['e'],init=init,values=v,labels=labels)
        record=dict(id=fid,eligible=ok,observed=v,classification=labels,split=sp,initial=init)
        print(json.dumps(record,ensure_ascii=False),file=f)
    assert len(groups)==576
    for k in ('SS','TT','ST','TS','AS','BS'):
        assert sum(res['lock_all_'+k].values())==120
    step('classify',1,1)
    return dict(counts={k:dict(v) for k,v in res.items()},example=examples)
def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode=='ops'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4431'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']=='ops'
    sid=par['run_id']
    title='三处交换的条件性反例和单步捷径'
    crit=('Descriptive on opened set. Distinct colours and three slots. Condition on correct I, S, T in a family. '
        'For SS and TT count retained single swap. ST and TS partition exact ordered, first-only, last-only, no change, reversed, other valid permutation, duplicated or absent, tie. '
        'Separate full and restricted counts. Do not infer a latent program. Also binary AS after both A and B pass. Count per domain.')
    plan.update(title='P4431 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='连续换色错误可能符合省略一步、倒序、重复命令只执行一次等可区分的行为。',
        principle='同一事实、指代、顺序和候选集下先核对两个单步与初态，再将双步输出与各个有效排列逐一比较。',
        alternatives='重复表述歧义、固定优先级、词面共现、近因和下一词的单独偏好。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4431-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','已经知道双步准确率低，现核对单步均通过后有多少仍出错及回答符合哪一步。回顾性诊断。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','query.npz','forecast.npz','case_results.jsonl']:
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
        receipt=client.submit(rid,manifest,status,json.dumps({k:v for k,v in report.get('counts',{}).items() if k.startswith('lock_')} or report,ensure_ascii=False))
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
