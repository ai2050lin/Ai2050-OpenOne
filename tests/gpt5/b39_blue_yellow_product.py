"""Explain a previously observed B39 reversal using the verified four-color archive."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

SCRIPT = Path(__file__).resolve()
RESULTS = ROOT / 'tests/gpt5/result'
SOURCE = RESULTS / 'routine-work/run-5waxvirz'
OUT = RESULTS / 'b39_blue_yellow_product_v1'
PARENT = 'routine-run-5waxvirz-1795680438956179800'
RECEIPT = '36f93b914a21de5ac324569b0c57b2d96d5ed56190a5960f0df242be5090a593'
UNITS = [8578,720,6346,16269]
FRAMES = ['confirm','heldout_frame']
FEATURES = ['additive','product','native']


def read(path):
    return json.loads(path.read_bytes())


def freeze():
    checked_dir(OUT,32*2**20,operation='蓝黄原场回顾')
    old=read(SOURCE/'protocol.json')
    selection=dict(parent=PARENT,receipt=RECEIPT,palette='蓝黄',units=UNITS,frames=FRAMES,
        exposure='Retrospective: both frame means of the net effect and archived cases previously exposed. No blind replication.',
        population='All original questions retained; compare matched B39/group cases from blue/yellow only, two disjoint sets of families.',
        components='N=clean-edit, C=clean-control, E=N-C. Native positive-to-negative if both targets in train have N>=0.10 and in test N<=-0.10 with sign-specific intervals excluding zero. Control-driven direction tested for C negative-to-positive independently. Both may change.',
        factors='g=SiLU(raw gate), u=raw up. Donor-minus-host additive = delta(g)*u_host + g_host*delta(u). Product adds delta(g)*delta(u). Measured donor-minus-host BF16 activation is a third diagnostic. Four features per model.',
        model='Separate ridge for each target and feature recipe. Fit only confirm families. Center predictors/target; use training product SD per coordinate for all recipes; zero SD=>1. Penalized sum of squares plus 1.0 times squared slope norm, intercept unpenalized. Baseline=training mean. No test outcomes used in fits.',
        target='Predict N on heldout_frame. Matched dose/parent behavior and numeric gates and native logits restoration required. >=24 distinct families per target/frame, no train/test or donor leakage across families.',
        test='In both target directions product holdout MSE at least 2% below additive AND training mean; lower bound of paired family bootstrap improvement >0 in all four comparisons. 40000 draws, seed 312302, equal-tailed Bonferroni four intervals. Relative L2 distance between analytic product and measured delta-A <=0.02 per cell. Descriptive component mean intervals corrected across 8 quantities (two arms x two targets x two frames).',
        limit='No cross-frame normalization on test and no original gradient for these specific blue/yellow hosts. No G-only or U-only interventions reported.')
    plan=old|dict(title='蓝黄句式反转的原生写入、旋转对照与 B39 门值乘积',
        objective='分离已知蓝黄净效应反转的两个来源，并检验四单元乘积能否跨句式改善逐题原生分差预测。',
        hypothesis='与旋转对照分开后原生写入也在两个目标方向反转；加入显式乘积项在两个方向都改善留出误差。',
        principle='只用已归档的原题、G/U/A、原生分差和等幅对照，在确认句式拟合，在另一组家族上评分。',
        criteria=selection['test'],alternatives='竞争色、旋转方向的读出、BF16 舍入、最终归一化和句式特有的隐状态。',
        analysis=dict(method_version='b39-blue-yellow-product.v1',selection=selection,
                      scoring_sha256=digest(selection),code_sha256=file_sha(SCRIPT),
                      required_artifact_roles=['native_field','case_results','questions','results']),
        entrypoint_sha256=file_sha(SCRIPT),execution_args=['analyze'])
    validate_plan(plan)
    frozen=OUT/'plan.json'
    if frozen.exists() and digest(read(frozen))!=digest(plan):
        raise ValueError('This version already has a different frozen plan')
    save(frozen,plan)
    print(digest(plan))


def interval(values, correction):
    x=np.asarray(values,dtype=np.float64)
    draws=np.random.default_rng(312302).integers(len(x),size=(40000,len(x)))
    alpha=.025/correction
    return np.quantile(x[draws].mean(axis=1),[alpha,1-alpha]).tolist()


def features(host,donor):
    g,u,a=host.astype(float)
    G,U,A=donor.astype(float)
    h=g/(1+np.exp(-g))
    H=G/(1+np.exp(-G))
    additive=(H-h)*u+h*(U-u)
    extra=(H-h)*(U-u)
    return dict(additive=additive.tolist(),interaction=extra.tolist(),product=(additive+extra).tolist(),
                native=(A-a).tolist())


def rows_for(plan,run,proof):
    shas={f['name']:f['sha256'] for f in proof['artifacts']}
    for name in ('case_results.jsonl','questions.jsonl','conclusion.json'):
        if file_sha(SOURCE/name)!=shas[name]:
            raise ValueError(name+' differs from the center receipt')
    questions={q['case_id']:q for q in map(json.loads,(SOURCE/'questions.jsonl').read_bytes().splitlines())}
    cases=list(map(json.loads,(SOURCE/'case_results.jsonl').read_bytes().splitlines()))
    if len(questions)!=len(cases) or set(questions)!={r['case_id'] for r in cases}:
        raise ValueError('Incomplete source corpus')
    summary=read(SOURCE/'conclusion.json')
    source_plan=read(SOURCE/'protocol.json')
    if (source_plan['analysis']['selection']['sites']['B39/group']!=[39,UNITS]
            or plan['acquisition']!=source_plan['acquisition'] or summary['state']!='completed'):
        raise ValueError('Source identity mismatch')
    cache={}
    output=[]
    for r in cases:
        key=r['case_id']
        q=questions[key]
        row=dict(run_id=run,case_id=key,family_id=r['family_id'],frame=r['split'],target=r['target'],rival=r['rival'],
                 source_run=PARENT,missing=None)
        output.append(row)
        if r['palette']!='蓝黄':
            row['missing']='保留原题索引，本分析预注册范围仅蓝黄'
            continue
        arm=r['effects'].get('B39/group',{})
        panel=r['split']+r['palette']
        if not (summary['numeric'][panel]['passed'] and summary['behavior'][panel]['passed'] and r['restored'] and arm.get('matched')):
            row['missing']='原行为、数值、等幅或原生恢复条件不足'
            continue
        name=r['native_file']
        if name not in cache:
            if file_sha(SOURCE/name)!=shas[name]:
                raise ValueError('Stale native field '+name)
            with np.load(SOURCE/name,allow_pickle=False) as z:
                cache[name]=(z['case_ids'].tolist(),z['b39'])
        ids,arr=cache[name]
        idx=r['native_row']
        donor=questions[ids[idx^1]]
        if (ids[idx]!=key or donor['case_id']==key or donor['family_id']!=q['family_id']
                or donor['split']!=q['split'] or donor['expected']!=r['rival'] or donor['palette']!='蓝黄'
                or q['expected']!=r['target'] or r['run_id']!=PARENT or arm['restore']!=r['clean']):
            raise ValueError('Donor, baseline or recipient mismatch')
        native=r['clean']-arm['edit']
        control=r['clean']-arm['control']
        row.update(N=native,C=control,E=native-control,clean=r['clean'],edit=arm['edit'],control=arm['control'],
                   dose=arm['dose'],control_dose=arm['control_dose'],first=r['actual_token_id'],
                   edit_first=arm['edit_token'],control_first=arm['control_token'],native_file=name,source_row=idx,
                   position=q['token']['read'],token=q['token']['ids'][q['token']['read']],donor=donor['case_id'],
                   features=features(arr[idx],arr[idx^1]))
        row['replay']='http://127.0.0.1:5184/?'+urlencode(dict(wb=1,lens='spatial',view='graph',gview='structure',
            snapshot=plan['acquisition']['model_snapshot'],observeMode='archive',observeArchive='phase3122-cross-colors',
            observeStudyCase=key,sblock=40,smodule='mlp',sindex=UNITS[0]))
    return output


def score(rows):
    by=defaultdict(list)
    for row in rows:
        if not row['missing']:
            by[row['frame'],row['target']].append(row)
    splits=[{r['family_id'] for (f,_),rs in by.items() if f==frame for r in rs} for frame in FRAMES]
    if splits[0]&splits[1]:
        raise ValueError('Family appears in both frames')
    panels={}
    fits={}
    for color in '蓝黄':
        for frame in FRAMES:
            rs=by[frame,color]
            if len(rs)!=len({r['family_id'] for r in rs}) or len(rs)<24:
                return dict(passed=False,missing='每个句式与目标至少需要24个不同家族')
            panel={k:dict(mean=float(np.mean([r[k] for r in rs])),ci=interval([r[k] for r in rs],8))
                   for k in ('N','C','E')}
            x,z=[np.array([r['features'][method] for r in rs]) for method in ('product','native')]
            panel.update(n=len(rs),relative_rounding=float(np.linalg.norm(x-z)/max(np.linalg.norm(z),1e-12)))
            panels[frame+color]=panel
        train,test=[by[f,color] for f in FRAMES]
        y=np.array([r['N'] for r in train])
        true=np.array([r['N'] for r in test])
        scale=np.std([r['features']['product'] for r in train],axis=0)
        scale[scale==0]=1
        prediction={'mean':np.full(len(test),y.mean())}
        slopes={}
        for method in FEATURES:
            x=np.array([r['features'][method] for r in train])
            center=x.mean(axis=0)
            centered=(x-center)/scale
            beta=np.linalg.solve(centered.T@centered+np.eye(len(UNITS)),centered.T@(y-y.mean()))
            z=np.array([r['features'][method] for r in test])
            prediction[method]=(z-center)/scale@beta+y.mean()
            slopes[method]=dict(center=center.tolist(),scale=scale.tolist(),slope=beta.tolist(),intercept=float(y.mean()))
        errors={name:(pred-true)**2 for name,pred in prediction.items()}
        mse={name:float(v.mean()) for name,v in errors.items()}
        bounds={name:interval(errors[name]-errors['product'],4) for name in ('mean','additive')}
        for i,r in enumerate(test):
            r['predicted_native']={name:float(v[i]) for name,v in prediction.items()}
        worst=test[int(np.argmax(errors['product']))]
        fits[color]=dict(mse=mse,gain_intervals=bounds,coefficients=slopes,worst=worst['case_id'],
            passed=bool(all(mse[name]>0 and mse['product']<=.98*mse[name] and bounds[name][0]>0 for name in bounds)
                        and all(panels[f+color]['relative_rounding']<=.02 for f in FRAMES)))
    def reversal(key,sign):
        for color in '蓝黄':
            a,b=[panels[f+color][key] for f in FRAMES]
            if min(sign*a['mean'],-sign*b['mean'])<.10 or min(sign*x for x in a['ci'])<=0 or min(-sign*x for x in b['ci'])<=0:
                return False
        return True
    return dict(panels=panels,fits=fits,native_reverses=reversal('N',1),control_reverses=reversal('C',-1),
                product_predicts=all(r['passed'] for r in fits.values()))


def execute(token):
    plan=read(OUT/'plan.json')
    if file_sha(SCRIPT)!=plan['entrypoint_sha256']:
        raise ValueError('Analysis script no longer matches the freeze')
    client=Client(token_file=token)
    proof=client.request('/runs/'+PARENT+'/receipt?verify=true')
    if (proof['receipt_sha256']!=RECEIPT or not proof['readback_verified'] or
            proof['plan_sha256']!=digest(read(SOURCE/'protocol.json'))):
        raise ValueError('Source receipt verification failed')
    receipt_file=OUT/'source-receipt.json'
    save(receipt_file,proof)
    pf=client.preflight(plan)
    save(OUT/'preflight.json',pf)
    rid='b39-blue-yellow-'+digest(plan)[:22]
    if any(i['suggestion'] in ('reuse_results','already_running') for i in pf['matches']):
        raise ValueError('Existing analysis found; inspect existing result')
    save(OUT/'registration.json',client.start(pf,rid,'analysis_only','首次逐题拆分蓝黄的原生与旋转分差；用同一四单元、同一预算跨句式比较带乘积和无乘积的预测。',PARENT))
    dest=checked_dir(OUT/rid,32*2**20,operation='蓝黄反转证据包')
    save(dest/'protocol.json',plan)
    shutil.copyfile(SCRIPT,dest/'test.py')
    shutil.copyfile(SOURCE/'questions.jsonl',dest/'questions.jsonl')
    roles={'protocol.json':'protocol','test.py':'script','questions.jsonl':'questions','conclusion.json':'results','output.log':'log','source-receipt.json':'reproducibility'}
    shutil.copyfile(receipt_file,dest/'source-receipt.json')
    try:
        rows=rows_for(plan,rid,proof)
        report=score(rows)|dict(run_id=rid,source_run=PARENT,source_receipt=RECEIPT,review='retrospective',state='completed')
        (dest/'case_results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf8')
        roles['case_results.jsonl']='case_results'
    except Exception as exc:
        report=dict(run_id=rid,state='failed',error=repr(exc))
    save(dest/'conclusion.json',report)
    (dest/'output.log').write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    rec=client.submit(rid,dest/'archive-files.json',report['state'],json.dumps(report,ensure_ascii=False))
    if rec['plan_sha256']!=digest(plan) or not rec['readback_verified']:
        raise ValueError('Result receipt mismatch')
    save(OUT/'closeout.json',dict(run=rid,path=str(dest),state=report['state'],receipt=rec['receipt_sha256'],evidence=rec['evidence_status']))
    print(report['state'],rid,rec['receipt_sha256'])
    if report['state']=='failed':
        raise RuntimeError(report['error'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','analyze'))
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    if args.action=='freeze':
        freeze()
    else:
        execute(args.token_file)
