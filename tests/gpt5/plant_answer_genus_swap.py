"""Test taxon specificity of a frozen answer-position predictor by swapping only its update."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode
import numpy as np
import plant_fruit_name_signal as names
import plant_organ_window_updates as previous
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=previous.OUT.parent/'plant_answer_genus_swap_v1_1'
RUN='plant-answer-genus-swap-v1-1'
METHOD='plant-answer-genus-swap.v1.1'
RULE='Reproduce the frozen Phase 3720 four-feature predictor at B24 to B31 from the same 22 training genera. Exchange ONLY the answer-position eleven-colour update across held taxa within panel and family; strict control also matches actual name token length. Keep the target plant, initial states, organ-word update, and target final logits fixed. Compare own MAE versus average over every other donor in the stratum, average first within genus then equally across botanical families. For permutation use 9999 independent uniform permutations within each stratum (identity allowed), same statistic, fixed seed. Eight panel/control tests, p corrected times 8. A control requires >=12 eligible genera and >=6 families, >=10% MAE reduction and corrected p<=.05 in all four panels. Keep singletons, wrong answers, losses, no selection. Uses already opened material. Only a model-prediction control, no native intervention.'


def check(cli,folder,rid,required):
    rec=cli.request('/runs/'+rid+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==read(folder/'readback.json')['receipt_sha256']
    h={r['name']:r['sha256'] for r in rec['artifacts']}
    for n in required:assert file_sha(folder/n)==h[n]
    return rec['receipt_sha256']


def run(fit):
    rows=lines(previous.OUT/'case_results.jsonl')
    info={q['case_id']:q for q in lines(names.OUT/'questions.jsonl') if q['cohort']=='fit'}
    original={q['case_id']:q for q in lines(previous.OUT/'questions.jsonl')}
    assert len(rows)==len(info)==192
    training=lines(fit/'questions.jsonl')
    idx={(q['family_id'],q['part']):i for i,q in enumerate(training) if q['cohort']=='discovery' and q['mode']=='common'}
    genera=sorted({k[0] for k in idx})
    assert len(genera)==22 and set(genera).isdisjoint(r['genus'] for r in rows)
    with np.load(fit/'layer-colour-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in training]
        i,j=np.array([[idx[g,v] for v in ('flower','fruit')] for g in genera]).T
        dx=f['scores'][j][:,[25,32],1:3]-f['scores'][i][:,[25,32],1:3]
        y=f['original'][j]-f['original'][i]
    def features(x):
        a=x[:,0];d=x[:,-1]-a
        return np.stack([a[:,0],a[:,1],d[:,0],d[:,1]],axis=-1)
    train=features(dx);test=features(np.array([r['trace'] for r in rows]))
    mu=train.mean(0);scale=np.sqrt(((train-mu)**2).mean((0,1)));scale[scale==0]=1
    design=((train-mu)/scale).reshape(-1,4)
    beta=np.linalg.lstsq(np.vstack([design,np.sqrt(.1*len(design))*np.eye(4)]),np.r_[(y-y.mean(0)).ravel(),np.zeros(4)],rcond=None)[0]
    own=y.mean(0)+((test-mu)/scale)@beta
    slope=beta[-1]/scale[-1]
    historical=np.array([r['predictions']['B24-B31']['both'] for r in rows])
    err=float(abs(historical-own).max())
    assert err<=1e-9
    actual=np.array([r['actual'] for r in rows])
    donor_feature=test[...,3]
    assert donor_feature.shape==actual.shape
    # Axis order is receiver, donor, colour. Delay all scoring until the plan is registered.
    forecast=own[:,None,:]+slope*(donor_feature[None,:,:]-donor_feature[:,None,:])
    losses=np.abs(forecast-actual[:,None,:]).mean(-1)
    detail=[]
    for i,row in enumerate(rows):
        fruit=row['ids'][1];q=info[fruit]
        assert q['input_ids']==original[fruit]['input_ids'] and q['family_id']==row['genus']
        detail.append(dict(ids=row['ids'],genus=row['genus'],mode=row['mode'],frame=row['frame'],family=q['botanical_family'],length=len(q['span']),
                        output=row['output'],references=row['refs'],native=row['actual'],own=own[i].tolist(),own_mae=float(losses[i,i]),comparisons={}))
    results={};rng=np.random.default_rng(372011)
    for mode in ('common','latin'):
        for frame in (0,1):
            panel=f'{mode}-{frame}';results[panel]={}
            for kind in ('family','family_length'):
                strata=defaultdict(list)
                for i,r in enumerate(detail):
                    if r['mode']==mode and r['frame']==frame:
                        strata[r['family'],r['length'] if kind=='family_length' else None].append(i)
                family_stats=defaultdict(list);nulls=defaultdict(list)
                for (family,_),members in strata.items():
                    if len(members)==1:
                        detail[members[0]]['comparisons'][kind]=dict(status='no_other_genus');continue
                    ids=np.array(members);n=len(ids)
                    null_perm=rng.random((9999,n)).argsort(axis=1)
                    nulls[family].append(losses[ids[None,:], ids[null_perm]])
                    for i in ids:
                        peers=[j for j in ids if i!=j]
                        borrowed=losses[i,peers].mean()
                        family_stats[family].append([losses[i,i],borrowed])
                        detail[i]['comparisons'][kind]=dict(status='matched',mean_borrowed_mae=float(borrowed),
                            donors=[dict(genus=rows[j]['genus'],ids=rows[j]['ids'],prediction=forecast[i,j].tolist(),mae=float(losses[i,j])) for j in peers])
                assert family_stats
                own_loss,wrong_loss=np.mean([np.mean(vals,axis=0) for vals in family_stats.values()],axis=0)
                null=np.mean([np.concatenate(parts,axis=1).mean(1) for parts in nulls.values()],axis=0)
                # Tolerance counts numeric ties (including identity permutations) against the hypothesis.
                p=float((1+(null<=own_loss+1e-12).sum())/10000)
                adj=min(1.,8*p);gain=float(1-own_loss/wrong_loss);nf=len(family_stats);ng=sum(map(len,family_stats.values()))
                results[panel][kind]=dict(families=nf,genera=ng,missing=48-ng,own_mae=float(own_loss),donor_mae=float(wrong_loss),
                    gain=gain,adjusted_p=adj,passed=bool(nf>=6 and ng>=12 and gain>=.10 and adj<=.05))
    write_questions(OUT/'case_results.jsonl',detail)
    save(OUT/'conclusion.json',dict(fit_genera=22,held_genera=48,panels=results,reconstruction_max_error=err,
                                passed={k:all(p[k]['passed'] for p in results.values()) for k in ('family','family_length')},new_gpu_seconds=0))
    colors=previous.parent.layers.COLORS
    lib=previous.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=(previous.HERE/'plant_answer_genus_swap_replay.html').read_text(encoding='utf8')
    html=html.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'same-question-3d.html').write_text(html.replace('__DATA__',json.dumps(dict(colors=colors,rows=detail)).replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,32*2**20,operation='答前预测的同科异属替换对照')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    f,fs=previous.source(cli,previous.parent.layers.OUT,('questions.jsonl','layer-colour-readouts.npz'))
    h=check(cli,previous.OUT,previous.RUN,['case_results.jsonl','questions.jsonl','protocol.json'])
    m=check(cli,names.OUT,read(names.OUT/'run-location.json')['run_id'],['questions.jsonl'])
    scripts=[Path(__file__),previous.HERE/'plant_answer_genus_swap_replay.html']
    failed=check(cli,previous.OUT.parent/'plant_answer_genus_swap_v1','plant-answer-genus-swap-v1',['protocol.json','conclusion.json'])
    selection=dict(rule=RULE,evidence=[h,m,fs],technical_retry_of=failed,scripts={p.name:file_sha(p) for p in scripts})
    if not (OUT/'registration.json').exists():
        history={}
        for key,v in [('method',METHOD),('q','属内错配'),('q','双位置'),('q','花果换词')]:
            rr=cli.request('/runs?'+urlencode({key:v,'limit':100}));history[v]=dict(total=rr['total'],ids=[r['id'] for r in rr['items']])
        if history[METHOD]['total']:raise ValueError('Existing method')
        save(OUT/'centre-search.json',history)
        plan=read(previous.OUT/'protocol.json')
        plan.update(title='同科异属的答前更新错配与花果选词保真度',objective=RULE,principle='Hold every other feature fixed and exchange only the answer-position update in the frozen predictor.',
            criteria='Each panel needs >=10% improvement, >=12 matched genera, >=6 families and eight-way adjusted permutation p<=.05.',
            hypothesis='B24 to B31 answer updates contain information about which genus was asked beyond the shared organ cue.',
            alternatives='Name length, family priors, later output formatting and taxon-specific but factually inaccurate preferences.',
            analysis=dict(method_version=METHOD,selection=selection,code_sha256=digest(selection['scripts']),scoring_sha256=digest(selection),required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
        validate_plan(plan);pre=cli.preflight(plan)
        assert any(x['run_id']==previous.RUN and 'same_acquisition_key' in x['reasons'] for x in pre['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pre)
        save(OUT/'registration.json',cli.start(pre,RUN,'analysis_only','仅调换已冻结预测器的答前更新，复用原属群、问题和中心归档。',previous.RUN))
    assert read(OUT/'protocol.json')['analysis']['selection']==selection
    shutil.copyfile(previous.OUT/'questions.jsonl',OUT/'questions.jsonl')
    run(f)
    (OUT/'runtime.log').write_text('Reconstructed held forecasts; 8 registered donor controls scored. No new model inference.\n',encoding='utf8')
    roles={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log',
           'preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility','same-question-3d.html':'derived'}
    for p in scripts:shutil.copyfile(p,OUT/p.name);roles[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','属级答前统计错配，含逐供体反例与缺测。')
    readback(center,OUT,RUN,receipt);print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':main()
