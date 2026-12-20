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

def wins(x):
    return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
def review(q,src,f):
    cases=q['cases'];cfg=q['design'];C=cfg['colors']
    oldstudy=cfg['stage']=='address'
    assert C=='红黄绿黑'
    report=read(src/'conclusion.json')
    assert report['anchor_pass']
    core=cases[::9 if oldstudy else 15]
    n=len(core)
    old=np.array([C.index(r['old']) for r in core])
    new=np.array([C.index(r['new']) for r in core])
    split=np.array([x['split'] for x in core])
    diag=np.eye(3,dtype=bool).reshape(-1)
    if oldstudy:
        rows=[json.loads(s) for s in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
        assert all(a['case_id']==b['case_id'] for a,b in zip(rows,cases,strict=True))
        rec=[r for r in rows if 'base' in r]
        good=np.array([r['eligible'] for r in rec[::3]])
        order=np.array([x['order'] for x in core]).argsort(1)
        def get(k):
            vals=np.array([r['scores'][k] for r in rec]).reshape(n,3,3,6).transpose(0,2,1,3)
            a=vals[np.arange(n)[:,None],order].reshape(n,9,6)[:,:,:4]
            expected=np.array([r['predictions'][k] for r in rec]).reshape(n,3,3).transpose(0,2,1).reshape(n,9)
            assert np.array_equal(expected,wins(a))
            return a
        tests={'edit':(get('main'),get('unit'))}
    else:
        with np.load(src/'path.npz') as file:
            good=(wins(file['base'][:,:3,:4])==old[:,None]).all(1)
            tests={k:(file[a][:,j:j+9,:4],file[b][:,j:j+9,:4]) for k,a,b,j in
                   [('edit','replay','unit',15),('fp','fpbase','fpunit',15),('natural','replay','unit',6),
                    ('pooled','replay','pooled',15),('constant','replay','constant',15)]}
    step('aligned',1,3)
    results={};lost={};savearr={}
    for name,(x,y) in tests.items():
        before=wins(x);after=wins(y)
        savearr[name]=np.stack([before,after])
        loss=(before==old[:,None])&(after!=old[:,None])&~diag[None]&good[:,None]
        lost[name]=loss
        change=y-x
        red=change[:,:,0]-change[:,:,1:].mean(-1)
        for s in ('disc','confirm','lock'):
            use=(split==s)&good
            u=use[:,None]&loss
            c=results.setdefault(s,{})
            def counter(mask):
                v=mask[:,None]&u
                return dict(n=int(mask.sum())*6,lost=int(v.sum()),red=int((v&(after==0)).sum()),
                    written=int((v&(after==new[:,None])).sum()),ties=int((v&(after<0)).sum()))
            c[name]=dict(total=counter(use),nonred=counter(use&(old!=0)&(new!=0)),write_red=counter(use&(new==0)),
                initial_red=counter(use&(old==0)),red_shift=float(red[use][:,~diag].mean()),
                max_red=int((change[use][:,~diag].argmax(2)==0).sum()),
                by_pair={C[i]+C[j]:counter(use&(old==i)&(new==j)) for i in range(4) for j in range(4) if i!=j})
            if name=='edit' and not oldstudy:
                assert c[name]['total']['lost']==report['metrics'][s]['written']['arms']['unit']['lost']
    step('count',2,3)
    np.savez_compressed(OUT/'map.npz',old=old,new=new,eligible=good,**savearr)
    for i,r in enumerate(core):
        def cases_lost(k):
            return [dict(edited=int(j//3),question=int(j%3),before=int(savearr[k][0,i,j]),
                         after=int(savearr[k][1,i,j])) for j in np.flatnonzero(lost[k][i])]
        record=dict(family=r.get('fid',r.get('family_id')),old=r['old'],new=r['new'],split=str(split[i]),names=r['names'],
              losses={k:cases_lost(k) for k in lost})
        if split[i]=='lock' and record['losses']['edit'] and 'example' not in results:
            results['example']=record
        print(json.dumps(record,ensure_ascii=False),file=f)
    step('done',3,3)
    return results

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode in ('bias','prior') and tag=='q14'
    src=BASE/'routine-work'/run
    OUT=BASE/'p4433'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    assert plan['analysis']['selection']['parameters']['stage']==('unit' if mode=='bias' else 'address')
    sid=par['run_id']
    pred=BASE/'p4433'/'before-unit-result.json'
    title='旧色保护损失的方向和并列拆分 '+mode
    crit=('Existing P4432 and local-prediction P4433 trials are separate. On initially correct triples, '
          'count new errors and changes to red, versus written hue. Exclude red both sides as an additional check. '
          'Compute per color-pair transition counts. For new experiment report average change of red against mean of three other logits. '
          'Report both BF16 and FP32 final readout where measured. Separate ambiguous ties. Controls and cases retained. '
          'Conditional error summaries are diagnostics only. Original P4432 was exposed. P4433 local forecast recorded after pilot and before main completion.')
    plan.update(title='P4433 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='末层611清零后的新增保护错误是否更倾向于红色，且是否等于写入色？',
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
    record=client.start(pf,rid,'analysis_only','已有汇总缺错误颜色，按原色和新色逐题追踪保护问题，分开并列和误写；沿用原始记录。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','conclusion.json','case_results.jsonl',('path.npz' if mode=='bias' else 'scalar.npz')]:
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
