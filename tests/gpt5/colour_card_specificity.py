"""Test reciprocal colour specificity on the already measured intervention matrix."""
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import binomtest
from green_source_shape_technical import CENTER,TOKEN_FILE,Client,Center,checked_dir,assert_closed,file_sha,parent_receipt,read,readback,save,digest,validate_plan
from white_source_shape_field_preflight import lines

BASE=Path(__file__).resolve().parent/'result'
PARENT=BASE/'colour_card_cross_layer_stable_kl_v1'
OUT=BASE/'colour_card_cross_layer_specificity_v1'
SCRIPT=Path(__file__).resolve()
RUN='qwen14-colour-card-cross-layer-specificity-v1'
METHOD='colour-card-frozen-group-opposite-colour-specificity.v1'
RULE='Retrospective after target-vs-shape results, before inspecting opposite-colour magnitude. For every one of four groups and both frames, compare candidate ablation vs its equal-size same-block control, then its targeted colour vs the other recorded colour within the same object. Use stable target alias log odds. Require median double difference >=0.25 log odds (half original target threshold) in each frame and family one-sided sign-test Bonferroni p<=.05 for all eight group/frame tests, at least 20 jointly correct families. Shape and raw damage medians descriptive. Does not upgrade the discovery co-occurrence gate. No new prompt, GPU or independent confirmation.'


def main():
    checked_dir(OUT,64*2**20,operation='既有原模型干预矩阵的对色选择性复核')
    api,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        hit=api.request('/runs?method='+METHOD+'&limit=5')
        if hit['total']:
            raise ValueError('Existing equivalent analysis')
        proof=parent_receipt(api,PARENT,('protocol.json','conclusion.json','case_results.jsonl','questions.jsonl'))
        if proof['status']!='current_center_verified':
            raise ValueError('Stable logits reanalysis must verify')
        plan=read(PARENT/'protocol.json')
        plan.update(title='跨颜色交叉对照能否排除通用抄色置信度',
                    objective='检查在同物、同层对照下，移除候选组对其目标色的影响是否超过另一种显式颜色。',
                    principle='用对应真答案对数胜算比较同家族、同问法的双重差值。',
                    hypothesis='灰色或白色候选在两个问法均有对色效应优势。',
                    alternatives='通用抄色、词面或输出先验、组与对照写入幅度不同。',
                    criteria=RULE)
        sel=dict(rule=RULE,source=proof)
        plan['analysis']=dict(method_version=METHOD,scoring_sha256=digest(sel),code_sha256=file_sha(SCRIPT),selection=sel,
                              required_artifact_roles=['results','case_results','questions','protocol','script','log','reproducibility'])
        validate_plan(plan)
        check=api.preflight(plan)
        save(OUT/'centre-search.json',hit)
        save(OUT/'preflight.json',check)
        save(OUT/'protocol.json',plan)
        if not any(p['run_id']==proof['run_id'] and 'same_acquisition_key' in p['reasons'] for p in check['matches']):
            raise ValueError('Missing parent lineage')
        reg=api.start(check,RUN,'analysis_only','原组级干预门未检验目标色与另一颜色的差别；对相同已归档矩阵比较四组全条件。',proof['run_id'])
        if reg['plan_sha']!=digest(plan):
            raise ValueError('Registered plan differs')
        save(OUT/'registration.json',reg)
    if file_sha(SCRIPT)!=read(OUT/'protocol.json')['analysis']['code_sha256']:
        raise ValueError('Scorer no longer matches registration')
    cells={(r['family'],r['frame'],r['task']):r for r in lines(PARENT/'case_results.jsonl')}
    if len(cells)!=144:
        raise ValueError('Incomplete paired results')
    families=sorted({f for f,_,_ in cells})
    groups=read(PARENT/'conclusion.json')['decisions']
    # The registered whole-panel result required all six clean entries for each family.
    if read(BASE/'routine-work'/Path(read(BASE/'colour_card_cross_layer_intervention_v1/run-location.json')['record']).name/'conclusion.json')['joint_families']!=len(families):
        raise ValueError('Incomplete clean behaviour requires explicit filtering')
    rows=[]
    summary={}
    for g in groups:
        target=g.split('-')[0]
        other='gray' if target=='white' else 'white'
        stats=[]
        for frame in (0,1):
            values=[]
            for f in families:
                extra={}
                for task in ('white','gray','shape'):
                    r=cells[f,frame,task]['odds_kl']
                    extra[task]=r['control-'+g][0]-r[g][0]
                diff=extra[target]-extra[other]
                values.append([extra[target],extra[other],extra['shape'],diff])
                rows.append(dict(group=g,family=f,frame=frame,matched_damage=extra,target_minus_other=diff))
            array=np.asarray(values)
            d=array[:,-1]
            n=np.count_nonzero(d)
            p=float(binomtest(np.count_nonzero(d>0),n,.5,alternative='greater').pvalue) if n else 1.
            med=np.median(array,axis=0).tolist()
            adj=min(1.,p*8)
            stats.append(dict(n=len(d),target_control_corrected=med[0],other_control_corrected=med[1],
                 shape_control_corrected=med[2],paired_median_target_minus_other=med[3],
                 positive=int((d>0).sum()),ties=int((d==0).sum()),p_adjusted=adj,
                 passed=len(d)>=20 and med[3]>=.25 and adj<=.05))
        summary[g]=dict(frames=stats,passed=all(s['passed'] for s in stats))
    save(OUT/'conclusion.json',dict(retrospective=True,new_gpu_seconds=0,families=len(families),groups=summary))
    with (OUT/'case_results.jsonl').open('w',encoding='utf-8') as out:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False),file=out)
    shutil.copyfile(PARENT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    (OUT/'runtime.log').write_text(f'{len(rows)} within-object comparisons.\n',encoding='utf-8')
    roles={'protocol.json':'protocol','case_results.jsonl':'case_results','questions.jsonl':'questions',
           'runtime.log':'log','conclusion.json':'results',SCRIPT.name:'script'}
    roles.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    rc=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else api.submit(RUN,manifest,'completed','四个冻结群在灰白两色与形状上的配对选择性。')
    readback(center,OUT,RUN,rc)
    assert_closed(center)
    print('Private readback',rc['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
