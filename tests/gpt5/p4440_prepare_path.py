"""Validate the original run, freeze follow-ups without changing any earlier record.
Does not start a run, execute a model or replace preflight by a local check.
"""
from pathlib import Path
from p4429_prepare import HERE,ROOT,read,save,file_sha,digest,check_write
from p4440_design import ARMS,FOODS,CRIT
from deploy.test_archive_client import Client,runtime_identity,validate_plan
from tokenizers import Tokenizer
import sys,copy,datetime,json,zipfile
D=HERE/'result/p4440'
W=HERE/'result/routine-work/run-ha0p98yt'
REC=HERE/'result/routine/run-ha0p98yt'
SID='routine-run-ha0p98yt-1797613840603485300'
def parent():
    check_write(D,5*2**30)
    q=read(W/'questions.json');parent=read(W/'protocol.json')
    pf=read(REC/'preflight.json');r=read(REC/'review.json')
    result=read(W/'conclusion.json')
    assert r['server_run_id']==SID and r['returncode']==0 and not r['stop_reason']
    assert r['conclusion']==result and result['pilot_pass']
    assert digest(parent)==pf['plan_sha256']==digest(read(D/'food.plan.json'))
    assert file_sha(W/'questions.json')==parent['questions_file_sha256']==file_sha(D/'food.questions.json')
    assert file_sha(W/'test.py')==parent['entrypoint_sha256']==file_sha(HERE/'p4440_order.py')
    assert parent['acquisition']['code_sha256']==digest([file_sha(W/'test.py'),file_sha(HERE/'p4440_design.py')])
    assert q['design']['foods']==FOODS and len(q['cases'])==248
    files=read(W/'archive-files.json')['files']
    identity={a['path']:file_sha(W/a['path']) for a in files}
    assert len(identity)==9
    native=read(W/'local-fields.json')['files']
    for v in native:
        p=W/v['name'];assert file_sha(p)==v['sha256'] and p.stat().st_size==v['bytes']
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    with zipfile.ZipFile(W/'scores.npz') as z:assert z.testzip() is None
    cases=[json.loads(line)['case_id'] for line in (W/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert cases==[v['case_id'] for v in q['cases']]
    ref=dict(run=SID,preflight=pf['preflight_id'],plan=digest(parent),sha256=identity,
             files=len(native),bytes=sum(v['bytes'] for v in native),records=len(cases))
    dest=D/'local-check.json'
    if dest.exists():assert read(dest)==ref
    else:save(dest,ref)
    print('local validation',ref['records'],ref['files'],ref['bytes'],r['archive_state'])
    return q,result,parent,ref
def cross(rows,tok):
    # Two missing cells: form controls the full sentence frame including answer format;
    # language of the requested part is an independent factor.
    cells={(r['item'],r['form'],r['order'],r['role']):r for r in rows}
    new=[]
    for r in rows:
        if r['role']==2:continue
        x=copy.deepcopy(r)
        p0=r['phrase']
        p1=cells[r['item'],1-r['form'],r['order'],r['role']]['phrase']
        assert r['text'].count('Part:\n'+p0+'\n')==1
        x['text']=r['text'].replace('Part:\n'+p0+'\n','Part:\n'+p1+'\n')
        x['case_id']='x'+r['case_id']
        x['phrase']=p1;x['role_form']=1-x['form']
        x['spans']={}
        t=tok.encode(x['text'],add_special_tokens=False)
        for k,prefix,value in [('P','Part:\n',p1),('N','Food:\n',r['noun'])]:
            a=x['text'].index(prefix)+len(prefix);b=a+len(value)
            ix=[j for j,(u,v) in enumerate(t.offsets) if u<b and v>a]
            assert tok.decode([t.ids[j] for j in ix])==value
            x['spans'][k]=ix
        x['ids']=t.ids
        loc=[x['spans'][k][-1] for k in x['order']]
        x['pos']=loc+[loc[-1]+1,len(t.ids)-1]
        assert len(t.ids)<=64 and tok.decode(t.ids)==x['text']
        new.append(x)
    assert len(new)==168 and len(set(r['text'] for r in rows+new))==416
    return new
def freeze():
    q,result,plan,ref=parent()
    assert len(result['eligible'])==24 and len(set(result['eligible']))==24
    tok=Tokenizer.from_file(str(ROOT/'models/hf/Qwen3-14B/tokenizer.json'))
    crossed=cross(q['cases'],tok)
    xfile=D/'crossed-inputs.json'
    x=dict(cases=crossed,source=ref,mode='DESIGN ONLY. No run or preflight. Missing off-diagonal cells only.',
        criteria='Reuse the 160 named part and 8 anonymous rows, never the item-only baselines as labels. Cross the two phrase sets with the two complete frames incl answer cues. For each order and group, count both-correct pairs, both-colour emission, pooled 11-group pairs and non-hue/multiple winners, relative to anonymized rows. Equal-weight per object; if either frame or part-name change reverses conclusions withhold broad binding. Second split still exposed, no confirmation claim. Do not attribute a frame effect specifically to suffix.')
    if xfile.exists():assert read(xfile)==x
    else:save(xfile,x)
    ds=q['design']
    ds.update(stage='path',arms=ARMS,criteria=CRIT,docs=dict(parent=ref,source='Completed local parent whose archive must be checked separately. No claim of independent verification.'))
    rows=[dict(r,original=j,prior_top=result['elig_top'][r['case_id']]) for j,r in enumerate(q['cases']) if r['case_id'] in result['eligible']]
    q['cases']=rows
    assert len(rows)==24 and all(r['role']<2 and r['stage'] in ['pilot','distinct'] for r in rows)
    path=D/'route.questions.json';pp=D/'route.plan.json'
    if path.exists():assert read(path)==q
    else:save(path,q)
    code=file_sha(HERE/'p4440_path.py')
    tags=dict(questions_file_sha256=file_sha(path),entrypoint_sha256=code)
    title='P4440 果蔬内外双问合格行的物名与部位直读、间接读取和同层对照'
    plan.update(title=title,objective=title,criteria=CRIT,family_ids=['food-part-order-path-v1'],**tags)
    plan['dataset'].update(id='food-part-order-path',revision='route',case_count=len(rows),content_sha256=digest(q),
        questions_file_sha256=tags['questions_file_sha256'],split_manifest_sha256=digest([[r['case_id'],r['stage'],r['genus']] for r in rows]),
        exposure='Conditioned on first-word success of both parts and orders; no new families; only first wording survived.')
    plan['acquisition'].update(inputs_sha256=digest([r['ids'] for r in rows]),environment_sha256=digest(runtime_identity()),
        code_sha256=digest([code,file_sha(Path(__file__)),file_sha(HERE/'p4440_design.py')]),capture=dict(layers=list(range(1,41)),
          readouts=['answer'],boundary='17 masks from all 40 blocks. Scores and top tokens at final query; original native sites stored in parent.'),**tags)
    plan['analysis'].update(selection=ds,method_version='p4440-order-path-v1',code_sha256=code,scoring_sha256=digest(CRIT))
    if pp.exists():
        old=read(pp);assert old['dataset']==plan['dataset'] and old['analysis']==plan['analysis'] and old['acquisition']['code_sha256']==plan['acquisition']['code_sha256']
        plan=old
    else:save(pp,plan)
    validate_plan(plan)
    print('frozen',len(rows),'diagnostic templates',len(crossed))
    return plan
if __name__=='__main__':
    plan=freeze()
    if len(sys.argv)>1:
        try:
            pf=Client(token_file=Path(sys.argv[1])).preflight(plan)
        except RuntimeError as e:
            if 'HTTP 507' not in str(e):raise
            save(D/'preflight-507.json',dict(status='blocked',plan_sha256=digest(plan),http=507,at=datetime.datetime.now().isoformat(),operation='preflight',run_started=False))
            print('archive storage full; no new run')
            raise SystemExit(2)
        save(D/'route.preflight.json',pf)
        print(pf['preflight_id'])
