"""Can a noun's unprompted binary color margin predict its response to a fallible report?"""
from pathlib import Path
import shutil
import numpy as np
from scipy.stats import binomtest

import colour_source_fallible_card as experiment
from green_source_shape_technical import (CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir,
    digest,file_sha,read,readback,save,validate_plan)
from white_source_shape_field_preflight import lines

OUT=experiment.OUT.parent/'colour_source_prior_transfer_v1'
SCRIPT=Path(__file__).resolve()
METHOD='qwen14-fallible-card-prior-transfer.v1'
RUN='qwen14-fallible-card-prior-transfer-v1'


def prepare(client,work):
    local=read(work/'server-receipt.json')
    live=client.request('/runs/'+local['run_id']+'/receipt?verify=true')
    if local['receipt_sha256']!=live['receipt_sha256'] or not live['readback_verified'] or live['archive_state']!='server_verified':
        raise ValueError('Acquisition not verified')
    files={x['name']:x['sha256'] for x in live['artifacts'] if x['availability']=='uploaded'}
    for name,h in files.items():
        if file_sha(work/name)!=h:
            raise ValueError('Archive source hash mismatch: '+name)
    if client.request('/runs?method='+METHOD+'&limit=1')['total']:
        raise ValueError('Analysis exists; reconcile registration')
    rules=read(OUT/'design-before-results.json')
    q=lines(work/'questions.jsonl')
    families=sorted({x['family'] for x in q},key=lambda f:digest([370403,f]))
    if len(families)!=48:
        raise ValueError('Wrong family count')
    sel=dict(rules=rules,fit=families[:24],evaluation=families[24:],source_files=files,parent=local['receipt_sha256'])
    plan=read(work/'protocol.json')
    plan.update(title='物名先验和记录证据的留出组合预测',objective='用未收到记录时的同物颜色分差预测收到记录后的分差',
                principle=rules['baselines'],hypothesis='A source shift or affine rule beats both simpler baselines in held nouns and another wording.',
                alternatives='Saturation, uniform copying, unrelated wording and individual noun effects.',criteria=rules['criterion'])
    plan['analysis']=dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(sel),selection=sel,
                         required_artifact_roles=['questions','case_results','results','script','protocol','log','reproducibility'])
    validate_plan(plan)
    check=client.preflight(plan)
    if not any(x['run_id']==local['run_id'] and 'same_acquisition_key' in x['reasons'] for x in check['matches']):
        raise ValueError('Exact acquisition was not matched')
    save(OUT/'preflight.json',check)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    reg=client.start(check,RUN,'analysis_only','在同一已许可模型采集上检验留出物名的先验与记录组合预测。',local['run_id'])
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Registration mismatch')
    save(OUT/'registration.json',reg)


def analyse(work):
    select=read(OUT/'protocol.json')['analysis']['selection']
    rows=lines(work/'case_results.jsonl')
    indexed={(r['family'],r['frame'],r['arm']):r['clean'] for r in rows}
    if len(rows)!=384 or len(indexed)!=384:
        raise ValueError('Need a complete acquisition')
    def margin(families,i,arm):
        return np.array([indexed[f,i,arm]['white_minus_gray'] for f in families],dtype=float)
    evaluations={}
    cases=[]
    for target in ('agree','conflict'):
        x=margin(select['fit'],0,'recall')
        y=margin(select['fit'],0,target)
        if np.ptp(x)==0:
            raise ValueError('No variation in training prior')
        slope,intercept=np.polyfit(x,y,1)
        shift=float(np.median(y-x))
        center=float(np.median(y))
        for frame in (0,1):
            held=select['evaluation']
            prior=margin(held,frame,'recall')
            truth=margin(held,frame,target)
            preds=dict(identity=prior,constant=np.full_like(prior,center),additive=prior+shift,affine=slope*prior+intercept)
            errors={name:np.abs(z-truth) for name,z in preds.items()}
            results={}
            for name,e in errors.items():
                results[name]=dict(mae=float(e.mean()),binary_white_gray_agree=int(np.sum((preds[name]>0)==(truth>0))))
                if name in ('additive','affine'):
                    comps={}
                    for baseline in ('identity','constant'):
                        delta=errors[baseline]-e
                        n=int(np.sum(delta!=0))
                        wins=int(np.sum(delta>0))
                        p=min(1.,16*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
                        comps[baseline]=dict(wins=wins,non_ties=n,corrected_p=p,
                                            passed=bool(e.mean()<=.8*errors[baseline].mean() and p<=.05))
                    results[name].update(comparisons=comps,passed=all(v['passed'] for v in comps.values()))
            evaluations[f'{target}-{frame}']=dict(models=results,coefficients=dict(slope=slope,intercept=intercept,shift=shift,center=center))
            for j,f in enumerate(held):
                cases.append(dict(family=f,frame=frame,report=target,truth=truth[j],no_report=prior[j],
                    predictions={k:v[j] for k,v in preds.items()},absolute_errors={k:v[j] for k,v in errors.items()}))
    families=select['fit']+select['evaluation']
    switches={}
    for j in (0,1):
        for a,b in [('recall','agree'),('recall','conflict'),('agree','conflict')]:
            pairs=[(indexed[f,j,a],indexed[f,j,b]) for f in families]
            switches[f'{a}-{b}-{j}']=dict(first_id_changed=sum(l['top']!=r['top'] for l,r in pairs),
                    white_to_gray=sum(l['label']=='white' and r['label']=='gray' for l,r in pairs),
                    gray_to_white=sum(l['label']=='gray' and r['label']=='white' for l,r in pairs),
                    binary_preference_changed=sum((l['white_minus_gray']>0)!=(r['white_minus_gray']>0) for l,r in pairs))
    save(OUT/'case_results.json',cases)
    save(OUT/'conclusion.json',dict(fit=24,evaluation=24,results=evaluations,paired_switches=switches,
        prospective_model_performance={f'{t}-{m}':all(evaluations[f'{t}-{f}']['models'][m]['passed'] for f in (0,1))
                       for t in ('agree','conflict') for m in ('affine','additive')},new_gpu_seconds=0))
    (OUT/'runtime.log').write_text('Read 384 archived clean observations. Predictions saved for 96 evaluation observations.\n',encoding='utf-8')


def main():
    checked_dir(OUT,300*2**20,operation='物名先验跨条件预测复核')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    loc=read(experiment.OUT/'run-location.json')
    work=Path(read(Path(loc['record'])/'review.json')['scratch'])
    if not (OUT/'registration.json').exists():
        prepare(client,work)
    if not (OUT/'conclusion.json').exists():
        analyse(work)
    roles={'questions.jsonl':'questions','runtime.log':'log','case_results.json':'case_results','conclusion.json':'results',
           'protocol.json':'protocol',SCRIPT.name:'script','design-before-results.json':'reproducibility',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility'}
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    path=OUT/'server-receipt.json'
    receipt=read(path) if path.exists() else client.submit(RUN,manifest,'completed','两种措辞下的同物名先验、来源及两项基线的预测比较。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
