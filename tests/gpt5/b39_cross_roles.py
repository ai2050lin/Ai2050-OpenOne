"""Paired target/rival comparisons on the verified, previously exposed four-color field."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import shutil
import sys
import traceback
from urllib.parse import urlencode
from urllib.request import Request

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').exists())
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

ENTRY = ROOT / 'tests/gpt5/b39_cross_roles.py'
OUT = ENTRY.parent / 'result/b39_cross_roles_v1'
SOURCE = OUT.parent / 'routine-work/run-5waxvirz'
PARENT = 'routine-run-5waxvirz-1795680438956179800'
PROOF = '36f93b914a21de5ac324569b0c57b2d96d5ed56190a5960f0df242be5090a593'
METHOD = 'b39-cross-role-native.v1'
UNITS = [8578, 720, 6346, 16269]
FRAMES = ('confirm', 'heldout_frame')
COLORS = '红蓝绿黄'
# label, first target/rival, second target/rival, estimand, expected behavior
CONTRASTS = [
    (f'固定竞争{r}', '蓝'+r, '黄'+r, 'H', 'positive') for r in '红绿'
] + [
    (f'固定竞争{r}', '蓝'+r, '黄'+r, 'U', 'positive') for r in '红绿'
] + [
    (f'固定目标{t}', t+'蓝', t+'黄', field, 'equivalent') for t in '红绿' for field in ('H','U')
] + [
    ('无蓝，固定竞争绿', '红绿', '黄绿', 'U', 'positive'),
    ('无蓝，固定竞争红', '绿红', '黄红', 'U', 'positive'),
    ('固定蓝目标', '蓝黄', '蓝红', 'H', 'equivalent'),
    ('固定蓝目标', '蓝黄', '蓝绿', 'U', 'equivalent'),
]
RULES = dict(parent=PARENT, receipt=PROOF, units=UNITS, primary_unit=16269,
    contrasts=CONTRASTS, frames=FRAMES, exposure='Phase 3122 opened. Old blue/yellow results motivated hypotheses. Two disjoint family sets tied to wording. No prospective validation.',
    identity='All 768 source prompts, 48 hashed shards; 32 different families per frame, 12 ordered colors per family. Compare within same family, queried object and source locations. For each contrast require exactly one changed color slot and identical remainder of token sequence. Last prompt token only. Native G,U,A of four units; H=SiLU(raw G) evaluated in float64 as a derived scalar.',
    eligibility='Require original panel behavior and numerical gates plus individual free_correct, native field and original read position. Preserve all missing reasons. No selective removal of eligible negative cases. Require at least 24 paired distinct families per contrast and frame. Independent denominator is 64 repeated families, not 768.',
    criteria='For H and U differences (first minus second) predicted positive requires >=75% valid families above +0.50 and simultaneous mean interval lower bound >0.50. Equivalent requires simultaneous mean interval strictly inside [-0.50,+0.50] and >=75% individual differences inside the band. For every contrast store sign, magnitude, CIs and failed IDs; strong opposite/other outcomes retained. 80000 bootstrap resamples of family means per frame, seed 313101, equal-tail Bonferroni across 12 contrasts x 2 frames. No change of thresholds. A descriptive only.',
    baselines='Using confirm only fit three lookup baselines (grand mean, target mean, rival mean) and additive target+rival OLS with first color omitted. Predict H, U for heldout_frame. Equal weight for 12 ordered colors per complete family. Report per-family squared errors and Bonferroni intervals across 8 paired model comparisons: target vs grand/rival and additive vs target/rival x 2 fields. Claim improvement only at >=10% MSE reduction and CI lower >0. At least 24 complete families in each split, no shared family. Wording and families change together. Grand/target/rival are descriptive conditional means, no target model inference without given color labels.',
    interpretation='Records measure observational response. Single-unit intervention, final residual and full logits missing in original field. No evidence here of a single-color detector, necessity, sufficiency or independent replication.')

def read(path):
    return json.loads(path.read_bytes())

def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]

def freeze():
    checked_dir(OUT,64*2**20,operation='冻结四色原场对照')
    if not all((OUT / f'query-{key}.json').exists() for key in ('unit','source','roles','method')):
        raise ValueError('Query center first')
    parent = read(SOURCE/'protocol.json')
    plan = parent | dict(title='B39/U16269 四色同题门值：固定竞争色与固定目标色',
        objective='区分蓝目标、黄竞争和句式对有效门及值的关联，检验无蓝条件。',
        hypothesis='固定竞争色时蓝目标门高于黄且值更正；同一非蓝目标面对蓝或黄时差别小。无蓝条件检验负值是否集中于黄目标。',
        principle='从相同原题、读出位置的已归档自然 G/U/A 计算家族内单词位对照和跨家族预测。',
        criteria=RULES['criteria'], alternatives='竞争色改变门值、句式家族差、颜色组合交互及编码尺度依赖。',
        analysis=dict(method_version=METHOD,selection=RULES,code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULES),
                      required_artifact_roles=['native_field','questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(plan)
    if (OUT/'plan.json').exists() and digest(read(OUT/'plan.json')) != digest(plan):
        raise ValueError('Frozen version already exists')
    save(OUT/'plan.json',plan)
    print(digest(plan))

def material(proof, run):
    hashes = {a['name']:a['sha256'] for a in proof['artifacts']}
    def checked(name):
        p=SOURCE/name
        if file_sha(p)!=hashes[name]:
            raise ValueError('Source hash mismatch '+name)
        return p
    qlist=lines(checked('questions.jsonl'))
    qs={q['case_id']:q for q in qlist}
    scores=lines(checked('case_results.jsonl'))
    original=read(checked('conclusion.json'))
    spec=read(checked('protocol.json'))
    if (len(qlist)!=768 or len(qs)!=768 or len(scores)!=768 or {s['case_id'] for s in scores}!=qs.keys()
            or spec['analysis']['selection']['sites']['B39/group'] != [39,UNITS] or original['state']!='completed'):
        raise ValueError('Incomplete source or unit map')
    cache={}
    records=[]
    for s in scores:
        q=qs[s['case_id']]
        family=q['family_id']
        t,r=s['target'],s['rival']
        p=q['token']['read']
        if (q['assigned'][q['target']]!=t or q['assigned'][1-q['target']]!=r or q['expected']!=t
               or q['prompt']!=s['input'] or p!=len(q['token']['ids'])-1 or family!=s['family_id']
               or q['split']!=s['split'] or q['palette']!=s['palette'] or s['run_id']!=PARENT):
            raise ValueError('Case/position mismatch')
        panel=q['split']+q['palette']
        missing=[]
        if not original['behavior'][panel]['passed'] or not s['free_correct']:
            missing.append('来源行为门或逐题自由作答未通过')
        if not original['numeric'].get(panel,{}).get('passed'):
            missing.append('来源数值门未通过')
        fields={}
        name=s.get('native_file')
        if not name:
            missing.append(s.get('missing') or '缺原场')
        else:
            if name not in cache:
                with np.load(checked(name),allow_pickle=False) as z:
                    cache[name]=(z['case_ids'].tolist(),z['b39'].copy())
            ids,arr=cache[name]; idx=s['native_row']
            if ids[idx]!=q['case_id'] or arr.shape!=(len(ids),3,4) or not np.isfinite(arr[idx]).all():
                raise ValueError('Raw field mismatch')
            g,u,a=arr[idx].astype(float)
            for k,uid in enumerate(UNITS):
                fields[str(uid)]=dict(G=g[k],U=u[k],A=a[k],H=g[k]/(1+np.exp(-g[k])))
        records.append(dict(case_id=q['case_id'],family_id=family,frame=q['split'],target=t,rival=r,
            position=p,token_id=q['token']['ids'][p],source_run=PARENT,run_id=run,units=fields,
            native_file=name,native_row=s.get('native_row'),missing=missing,contrasts=[]))
    if len(cache)!=48:
        raise ValueError('Source shard count changed')
    return qs,records

def confidence(values, comparisons):
    a=np.asarray(values,float)
    draws=np.random.default_rng(313101).integers(len(a),size=(80000,len(a)))
    return np.quantile(a[draws].mean(axis=1),[.025/comparisons,1-.025/comparisons]).tolist()

def design(t,r):
    return [1]+[float(t==k) for k in COLORS[1:]]+[float(r==k) for k in COLORS[1:]]

def models(groups):
    complete={f:[list(c.values()) for c in gs.values() if len(c)==12 and all(not x['missing'] for x in c.values())] for f,gs in groups.items()}
    sizes={k:len(v) for k,v in complete.items()}
    result=dict(families=sizes)
    if min(sizes.values())<24:
        return result|dict(missing='完整家族不足24')
    train=[r for fam in complete[FRAMES[0]] for r in fam]
    for field in ('H','U'):
        ys=np.array([r['units']['16269'][field] for r in train])
        grand=float(ys.mean())
        means={k:{c:float(ys[[r[k]==c for r in train]].mean()) for c in COLORS} for k in ('target','rival')}
        slopes=np.linalg.lstsq([design(r['target'],r['rival']) for r in train],ys,rcond=None)[0]
        errors=defaultdict(list)
        for fam in complete[FRAMES[1]]:
            within=defaultdict(list)
            for r in fam:
                scores=dict(grand=grand,target=means['target'][r['target']],rival=means['rival'][r['rival']],
                            additive=float(slopes@design(r['target'],r['rival'])))
                r.setdefault('predictions',{})[field]=scores
                for k,v in scores.items():
                    within[k].append((v-r['units']['16269'][field])**2)
            for k,v in within.items():
                errors[k].append(np.mean(v))
        mse={k:float(np.mean(v)) for k,v in errors.items()}
        tests={}
        for a,b in [('target','grand'),('target','rival'),('additive','target'),('additive','rival')]:
            ci=confidence(np.array(errors[b])-errors[a],8)
            tests[a+' vs '+b]=dict(ci=ci,passed=ci[0]>0 and mse[a]<=.90*mse[b])
        result[field]=dict(mse=mse,tests=tests,means=means,grand=grand,slopes=slopes.tolist())
    return result

def score(qs,records):
    groups={f:defaultdict(dict) for f in FRAMES}
    for row in records:
        fam=groups[row['frame']][row['family_id']]
        key=row['target']+row['rival']
        if key in fam:
            raise ValueError('Duplicate family/ordered color')
        fam[key]=row
    if (set(groups[FRAMES[0]]) & set(groups[FRAMES[1]]) or any(len(gs)!=32 or any(len(v)!=12 for v in gs.values()) for gs in groups.values())):
        raise ValueError('Family identities incomplete or overlap')
    panels={}
    for frame,gs in groups.items():
        for label,first,second,field,expect in CONTRASTS:
            key=f'{label} {first}-{second} {field}'
            values=[]; fails=[]; exclusions=[]
            for family,case in gs.items():
                a,b=case[first],case[second]
                qa,qb=qs[a['case_id']],qs[b['case_id']]
                slots=qa['token']['slots']
                slot=slots[qa['target'] if first[0]!=second[0] else 1-qa['target']]
                different=[i for i,(x,y) in enumerate(zip(qa['token']['ids'],qb['token']['ids'],strict=True)) if x!=y]
                if (different!=[slot] or qa['target']!=qb['target'] or slots!=qb['token']['slots'] or qa['labels']!=qb['labels']):
                    raise ValueError('Unmatched text or changed more than the intended slot')
                if a['missing'] or b['missing']:
                    exclusions.append([a['case_id'],b['case_id'],a['missing'],b['missing']])
                    continue
                delta=float(a['units']['16269'][field]-b['units']['16269'][field])
                ok=delta>.5 if expect=='positive' else abs(delta)<=.5
                for current,other,side in [(a,b,'first'),(b,a,'second')]:
                    current['contrasts'].append(dict(key=key,other=other['case_id'],side=side,field=field,delta=delta,ok=ok))
                values.append(delta)
                if not ok: fails.append([a['case_id'],b['case_id'],delta])
            ci=confidence(values,24) if len(values)>=24 else None
            passed=bool(ci and len(values)-len(fails)>=.75*len(values) and
                        (ci[0]>.5 if expect=='positive' else ci[0]>-.5 and ci[1]<.5))
            panels[frame+' '+key]=dict(expect=expect,n=len(values),pass_count=len(values)-len(fails),
                    mean=float(np.mean(values)) if values else None,ci=ci,passed=passed,counterexamples=fails,missing=exclusions)
    return dict(panels=panels,predictions=models(groups))

def execute(cli):
    plan=read(OUT/'plan.json')
    if plan['entrypoint_sha256']!=file_sha(ENTRY) or plan['acquisition']!=read(SOURCE/'protocol.json')['acquisition']:
        raise ValueError('Freeze mismatch')
    source=cli.request('/runs/'+PARENT+'/receipt?verify=true')
    if source['receipt_sha256']!=PROOF or not source['readback_verified'] or source['plan_sha256']!=digest(read(SOURCE/'protocol.json')):
        raise ValueError('Unverified parent')
    pf=cli.preflight(plan); save(OUT/'preflight.json',pf)
    if not any(m['run_id']==PARENT and m['suggestion']=='reuse_acquisition' for m in pf['matches']) or any(m['suggestion'] in ('reuse_results','already_running') for m in pf['matches']):
        raise ValueError('Inspect prior matching study')
    run='b39-cross-role-'+digest(plan)[:22]
    dest=checked_dir(OUT/run,64*2**20,operation='四色门值比较')
    save(OUT/'registration.json',cli.start(pf,run,'analysis_only','固定另一颜色与题面，只改变一个颜色槽；比较目标身份、竞争身份对 B39/U16269 自然门和值的跨家族预测。',PARENT))
    save(dest/'protocol.json',plan);save(dest/'source-receipt.json',source)
    shutil.copyfile(ENTRY,dest/'test.py')
    roles={'protocol.json':'protocol','test.py':'script','source-receipt.json':'reproducibility','conclusion.json':'results','output.log':'log'}
    report=dict(run_id=run,source_run=PARENT,source_receipt=PROOF,evidence='retrospective_unreviewed')
    with (dest/'output.log').open('w',encoding='utf8',buffering=1) as log:
        try:
            print('Checking 48 source shards and 768 questions',file=log,flush=True)
            qs,records=material(source,run)
            shutil.copyfile(SOURCE/'questions.jsonl',dest/'questions.jsonl')
            roles['questions.jsonl']='questions'
            print('Computing 24 family contrasts and two cross-family response forecasts',file=log,flush=True)
            report.update(score(qs,records),state='completed',cases=len(records),families=len({r['family_id'] for r in records}))
            with (dest/'case_results.jsonl').open('w',encoding='utf8') as stream:
                for r in records:
                    stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
            roles['case_results.jsonl']='case_results'
        except Exception as exc:
            report.update(state='failed',error=repr(exc))
            traceback.print_exc(file=log)
        print(report['state'],file=log,flush=True)
    save(dest/'conclusion.json',report)
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    receipt=cli.submit(run,dest/'archive-files.json',report['state'],json.dumps({k:v for k,v in report.items() if k not in ('panels','predictions')},ensure_ascii=False))
    if receipt['plan_sha256']!=digest(plan) or not receipt['readback_verified']:
        raise ValueError('Completion receipt mismatch')
    save(OUT/'closeout.json',dict(run=run,path=str(dest),source=PARENT,receipt=receipt['receipt_sha256'],state=report['state'],evidence=receipt['evidence_status']))
    print(report['state'],run,flush=True)
    if report['state']=='failed':raise RuntimeError(report['error'])

def readback(cli):
    close=read(OUT/'closeout.json'); dest=Path(close['path'])
    rec=cli.request('/runs/'+close['run']+'/receipt?verify=true')
    item=next(a for a in rec['artifacts'] if a['name']=='case_results.jsonl')
    with cli.http.open(Request(cli.base+'/api/test-archive/objects/'+item['sha256'],headers=cli.auth),timeout=90) as f:
        blob=f.read()
    if (hashlib.sha256(blob).hexdigest()!=item['sha256'] or blob!=(dest/'case_results.jsonl').read_bytes() or rec['receipt_sha256']!=close['receipt']):
        raise ValueError('Readback mismatch')
    coverage={}
    for k,q in [('type',dict(method=METHOD,decision='analysis_only')),('exact',dict(method=METHOD,target='B39/U16269')),('text',dict(method=METHOD,q='B39/U16269'))]:
        res=cli.request('/runs?'+urlencode(q))
        coverage[k]=dict(total=res['total'],found=any(i['id']==close['run'] for i in res['items']))
    save(OUT/'center-readback.json',dict(coverage=coverage,receipt=rec['receipt_sha256'],rows=len(blob.splitlines()),sha=item['sha256']))
    print(coverage)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','analyze','readback'])
    p.add_argument('--token-file',type=Path)
    args=p.parse_args()
    if args.action=='freeze':freeze()
    else:
        client=Client(token_file=args.token_file)
        (execute if args.action=='analyze' else readback)(client)
