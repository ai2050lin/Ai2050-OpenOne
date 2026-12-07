"""Transfer the B24--B31 answer update between descriptions of the identical plant."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode
import numpy as np
import plant_answer_genus_swap as swap
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
                                         read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

METHOD='plant-answer-alias-transfer.v1'
RUN='plant-answer-alias-transfer-v1'
OUT=swap.OUT.parent/'plant_answer_alias_transfer_v1'
TRANSFERS={'name':(True,False),'frame':(False,True),'both':(True,True)}
RULE='Does the answer update identify the same species across an alternate name and/or alternate wording? Use exactly the original 22-genus frozen B24-B31 four-feature estimator. Only the answer update comes from the donor; target starting readouts, organ update and scoring target stay native to the receiver. Within each of four receiver panels use 3 source panels (change name only, frame only, both), each compared against all different-genus donors in that same source panel and same family. Strict control also requires source name length equal to the correct donor name length. All eligible taxa and incorrect original answers retained. Average first across unlike donors, then taxa then equally across botanical families. 9999 within-stratum donor permutations, fixed seed, 24-way correction. Each transfer/control passes only if all four panels have >=12 eligible genera, >=6 families, >=10% MAE improvement and corrected one-sided p<=.05. Compare the transferred correct-taxon forecast to own native-view prediction descriptively. No causal and no blind or botanical accuracy claim.'


def calculate(fit):
    rows=lines(swap.OUT/'case_results.jsonl')
    upstream=lines(swap.previous.OUT/'case_results.jsonl')
    assert [r['ids'] for r in rows]==[r['ids'] for r in upstream]
    cases=lines(fit/'questions.jsonl')
    ix={(r['family_id'],r['part']):i for i,r in enumerate(cases) if r['cohort']=='discovery' and r['mode']=='common'}
    fit_genera=sorted({k[0] for k in ix})
    assert len(fit_genera)==22 and set(fit_genera).isdisjoint(r['genus'] for r in rows)
    i,j=np.array([[ix[g,k] for k in ('flower','fruit')] for g in fit_genera]).T
    with np.load(fit/'layer-colour-readouts.npz',allow_pickle=False) as data:
        assert data['ids'].tolist()==[r['case_id'] for r in cases]
        x=data['scores'][j][:,[25,32],1:3]-data['scores'][i][:,[25,32],1:3]
        y=data['original'][j]-data['original'][i]
    init=x[:,0];diff=x[:,1]-init
    train=np.stack([init[:,0],init[:,1],diff[:,0],diff[:,1]],axis=-1)
    mu=train.mean(0);scale=np.sqrt(((train-mu)**2).mean((0,1)));scale[scale==0]=1
    design=((train-mu)/scale).reshape(-1,4)
    beta=np.linalg.solve(design.T@design+.1*len(design)*np.eye(4),design.T@(y-y.mean(0)).ravel())
    slope=beta[3]/scale[3]
    trace=np.array([r['trace'] for r in upstream])
    signal=trace[:,-1,1]-trace[:,0,1]
    own=np.array([r['own'] for r in rows]);actual=np.array([r['native'] for r in rows])
    forecasts=own[:,None,:]+slope*(signal[None,:,:]-signal[:,None,:])
    loss=abs(forecasts-actual[:,None,:]).mean(-1)
    idx={(r['genus'],r['mode'],r['frame']):i for i,r in enumerate(rows)}
    assert len(idx)==192
    same_view_err=0.
    for i,r in enumerate(rows):
        for donor in r['comparisons']['family'].get('donors',[]):
            j=idx[donor['genus'],r['mode'],r['frame']]
            same_view_err=max(same_view_err,float(abs(forecasts[i,j]-donor['prediction']).max()))
    assert same_view_err<1e-9
    detail=[{k:v for k,v in row.items() if k!='comparisons'}|dict(transfers={}) for row in rows]
    results={};rng=np.random.default_rng(372201)
    for move,(change_name,change_frame) in TRANSFERS.items():
        results[move]={}
        for mode in ('common','latin'):
            for frame in (0,1):
                panel=f'{mode}-{frame}';results[move][panel]={}
                srcmode=('latin' if mode=='common' else 'common') if change_name else mode
                srcframe=1-frame if change_frame else frame
                for cond in ('family','family_length'):
                    strata=defaultdict(list)
                    for i,r in enumerate(rows):
                        if (r['mode'],r['frame'])!=(mode,frame):continue
                        j=idx[r['genus'],srcmode,srcframe]
                        assert rows[j]['family']==r['family'] and i!=j
                        strata[r['family'],rows[j]['length'] if cond=='family_length' else None].append((i,j))
                        detail[i]['transfers'].setdefault(move,{})[cond]=dict(right_ids=rows[j]['ids'],right_length=rows[j]['length'],
                            right=forecasts[i,j].tolist(),right_mae=float(loss[i,j]),donors=[])
                    nulls=defaultdict(list);stats=defaultdict(list);counter=[]
                    for (family,_),pairs in strata.items():
                        if len(pairs)<2:continue
                        a,b=np.array(pairs).T
                        permutations=rng.random((9999,len(a))).argsort(axis=1)
                        nulls[family].append(loss[a[None,:],b[permutations]])
                        for i,j in pairs:
                            others=b[b!=j];wrong=float(loss[i,others].mean())
                            stats[family].append([loss[i,j],wrong,loss[i,i]])
                            record=detail[i]['transfers'][move][cond]
                            record.update(donors=[dict(ids=rows[k]['ids'],genus=rows[k]['genus'],mae=float(loss[i,k]),forecast=forecasts[i,k].tolist()) for k in others],
                                          other_mean_mae=wrong)
                            counter.append((float(loss[i,j]-wrong),rows[i]['genus']))
                    nf=len(stats);ng=sum(len(v) for v in stats.values())
                    assert nf>0 and ng>0
                    right,wrong,native=np.mean([np.mean(v,0) for v in stats.values()],0)
                    null=np.mean([np.concatenate(v,1).mean(1) for v in nulls.values()],0)
                    p=min(1.,24*(1+(null<=right+1e-12).sum())/10000.)
                    gain=1-right/wrong;worst=max(counter)
                    results[move][panel][cond]=dict(families=nf,genera=ng,missing=48-ng,correct_donor_mae=float(right),other_mae=float(wrong),
                        native_mae=float(native),gain=float(gain),corrected_p=float(p),worst_genus=worst[1],worst_gap=worst[0],
                        passed=bool(nf>=6 and ng>=12 and gain>=.1 and p<=.05))
    gates={m:{k:all(panel[k]['passed'] for panel in view.values()) for k in ('family','family_length')} for m,view in results.items()}
    write_questions(OUT/'case_results.jsonl',detail)
    save(OUT/'conclusion.json',dict(panels=results,gates=gates,prior_control_max_error=same_view_err,slope=float(slope),new_gpu_seconds=0))
    lib=swap.previous.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=(swap.previous.HERE/'plant_answer_alias_replay.html').read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'same-plant-3d.html').write_text(page.replace('__DATA__',json.dumps(dict(rows=detail,colors=swap.previous.parent.layers.COLORS)).replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,64*2**20,operation='跨学名俗名换属预测对照')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    fit,fs=swap.previous.source(cli,swap.previous.parent.layers.OUT,('questions.jsonl','layer-colour-readouts.npz'))
    parents=[swap.check(cli,swap.OUT,swap.RUN,['case_results.jsonl','questions.jsonl','protocol.json','conclusion.json']),
             swap.check(cli,swap.previous.OUT,swap.previous.RUN,['case_results.jsonl']),fs]
    scripts=[Path(__file__),swap.previous.HERE/'plant_answer_alias_replay.html']
    rule=dict(rule=RULE,parents=parents,scripts={p.name:file_sha(p) for p in scripts})
    if not (OUT/'registration.json').exists():
        history={}
        for k,val in [('method',METHOD),('q','同科异属'),('q','花果'),('q','跨别名')]:
            r=cli.request('/runs?'+urlencode({k:val,'limit':100}));history[val]=dict(total=r['total'],ids=[a['id'] for a in r['items']])
        if history[METHOD]['total']:raise ValueError('Existing run')
        save(OUT/'centre-search.json',history)
        plan=read(swap.OUT/'protocol.json')
        plan.update(title='同一植物跨俗名学名和句式的答前更新迁移',objective=RULE,principle='Transfer only the residual-derived answer update in a frozen statistical predictor across source views.',
            hypothesis='Plant-specific updates can be recognized across natural naming and phrasing changes.',
            alternatives='Surface form or wording-specific prediction, family effects, static name identity, and inconsistent model behaviour.',
            criteria='Four panels for each registered move and control. >=12 genera, >=6 families, >=10% gain, corrected p<=.05 in all four.',
            analysis=dict(method_version=METHOD,selection=rule,code_sha256=digest(rule['scripts']),scoring_sha256=digest(rule),required_artifact_roles=['questions','case_results','protocol','results','log','script','reproducibility']))
        validate_plan(plan);c=cli.preflight(plan)
        assert any(x['run_id']==swap.RUN and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',c)
        save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','同属和错属均改用另一种表述，为回答更新增加实体身份的跨表述对照。',swap.RUN))
    assert read(OUT/'protocol.json')['analysis']['selection']==rule
    shutil.copyfile(swap.OUT/'questions.jsonl',OUT/'questions.jsonl')
    calculate(fit)
    (OUT/'runtime.log').write_text('24 panel/transfer/control comparisons. Prior same-view predictions verified.\n',encoding='utf8')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','same-plant-3d.html':'derived','protocol.json':'protocol','runtime.log':'log',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility','conclusion.json':'results'}
    for p in scripts:shutil.copyfile(p,OUT/p.name);roles[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','同植物跨表述读数迁移，保留全部供体和缺测。')
    readback(center,OUT,RUN,rec);print('Verified',rec['receipt_sha256'],read(OUT/'conclusion.json')['gates'],flush=True)


if __name__=='__main__':main()
