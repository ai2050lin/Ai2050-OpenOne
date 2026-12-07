"""Compare same-block name and answer readouts on the same independently held genera."""
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
import plant_fruit_name_signal as study
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions
from white_source_shape_field_preflight import lines

OUT=study.OUT.parent/'plant_fruit_name_answer_site_v1'
SCRIPT=Path(__file__)
METHOD='plant-fruit-name-versus-answer-same-layer.v1'
RUN='plant-fruit-name-versus-answer-same-layer-v1'
RULES=dict(scope='Post hoc analysis after prior 48 new genera have been opened. Same original fit/test split, no layer search and no additional GPU. Forecast native 11-colour scores only; physical reference accuracy already failed.',
    question='At the same B8, B16, B24 or B31, does reading the answer position after the question improve over reading the earlier name? Compare matched algorithms, at each site independently fitted on original 48 common names/frame 0.',
    methods='Direct: identical RMSNorm and native alias-group logit lens at each site, centered across colours. For each site and block train one common slope and per-colour intercept to map direct scores to final centered native logits. Kernel: each site separately contributes an entire 5120-d native vector to identical equal-energy lexical/family control and ridge .5. Recompute paired name predictions against previously archived values to <=1e-9; no final state or future token in held predictors.',
    gate='A method/block passes only when the answer predictor improves genus-mean MAE by >=10% relative to all three comparators (same algorithm reading name, static lexical/family model, training organ mean) on each of four name/frame panels. One-sided paired exact sign-test p times 96 (2 methods x 4 blocks x 4 panels x 3 comparisons) <=.05 in every comparison. Direct and kernel evaluated separately. No causal or earliest-present claim. Classes and free-output correctness never used to fit or select.')


def inputs(client):
    loc=read(study.OUT/'run-location.json')
    record=Path(loc['record'])
    work=Path(read(record/'review.json')['scratch'])
    live=client.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    hashes={r['name']:r['sha256'] for r in live['artifacts']}
    needs=['protocol.json','questions.jsonl','case_results.jsonl','site-colour-readouts.npz','name-predictions.jsonl','conclusion.json']+sorted(k for k in hashes if k.startswith('fields-'))
    if live['receipt_sha256']!=read(record/'server-receipt.json')['receipt_sha256'] or not live['readback_verified'] or len(needs)!=54:
        raise ValueError('Native archive incomplete')
    if any(file_sha(work/n)!=hashes[n] for n in needs):
        raise ValueError('Input differs from verified archive')
    return work,loc['run_id'],dict(receipt=live['receipt_sha256'],files={n:hashes[n] for n in needs})


def score(work):
    qs=lines(OUT/'questions.jsonl')
    previous=lines(work/'name-predictions.jsonl')
    if [q['case_id'] for q in qs]!=[r['id'] for r in previous]:
        raise ValueError('Wrong prompt order')
    fit=[i for i,q in enumerate(qs) if (q['cohort'],q['mode'],q['frame'])==('fit','common',0)]
    held=[i for i,q in enumerate(qs) if q['cohort']=='held']
    y=np.array([r['actual'] for r in previous])
    avg=y[fit].mean(0)
    with np.load(work/'site-colour-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in qs]
        lens=f['scores'][:,:,[1,2],:]
    blocks=study.scoring.BLOCKS
    fields=[]
    for off in range(0,len(qs),8):
        with np.load(work/f'fields-{off//8:02}.npz',allow_pickle=False) as f:
            assert f['case_ids'].tolist()==[q['case_id'] for q in qs[off:off+8]]
            bits=f['hs'][:,[b+1 for b in blocks],1:]
            fields.extend(study.parent.layers.local.unpack(bits))
    full=np.stack(fields)
    core=study.scoring.static_kernel(qs,fit)
    static=study.scoring.regression(core,fit,y)
    predicted={'prior':np.tile(avg,(len(qs),1)),'static':static}
    for j,b in enumerate(blocks):
        for site,label in enumerate(('name','answer')):
            key=f'{b}/{label}'
            v=lens[:,b+1,site]
            u=v[fit]-v[fit].mean(0)
            slope=np.sum(u*(y[fit]-avg))/np.sum(u*u)
            predicted['direct/'+key]=avg+slope*(v-v[fit].mean(0))
            k=study.scoring.kernels(full[:,j,site],fit)
            predicted['kernel/'+key]=study.scoring.regression((core+k)/2,fit,y)
    norm_error=max(float(np.abs(predicted[f'kernel/{b}/name'][held]-np.array([previous[i]['pred'][f'B{b}']['native'] for i in held])).max()) for b in blocks)
    if norm_error>1e-9:
        raise ValueError('Previously registered kernel readout not reproducible')
    losses={k:abs(v-y).mean(1) for k,v in predicted.items()}
    metric={}
    decision={}
    for method in ('direct','kernel'):
        decision[method]={}
        for b in blocks:
            results={}
            for mode in ('common','latin'):
                for frame in (0,1):
                    idx=[i for i in held if qs[i]['mode']==mode and qs[i]['frame']==frame]
                    name=f'{method}/{b}/name'
                    endpoint=losses[f'{method}/{b}/answer'][idx]
                    comps={}
                    for comp,key in [('name',name),('static','static'),('prior','prior')]:
                        base=losses[key][idx]
                        wins=int((endpoint<base).sum())
                        n=int((endpoint!=base).sum())
                        p=min(1.,96*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
                        gain=float(1-endpoint.mean()/base.mean())
                        comps[comp]=dict(gain=gain,baseline=float(base.mean()),mae=float(endpoint.mean()),wins=wins,n=len(idx),adjusted_p=p,passed=bool(gain>=.10 and p<=.05))
                    results[f'{mode}-{frame}']=comps
            metric[f'{method}/B{b}']=results
            decision[method][str(b)]=all(c['passed'] for group in results.values() for c in group.values())
    rows=[]
    for i in held:
        q=qs[i]
        rows.append(dict(case_id=q['case_id'],mode=q['mode'],frame=q['frame'],genus=q['family_id'],actual=y[i].tolist(),
            output=previous[i]['output'],refs=q['answers'],predictions={k:v[i].tolist() for k,v in predicted.items()},mae={k:float(v[i]) for k,v in losses.items()}))
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(cases=len(held),genera=len(held)//4,metrics=metric,gates=decision,name_reproduction_error=norm_error,new_gpu_seconds=0))


def main():
    checked_dir(OUT,64*2**20,operation='复用原场对照物名与答前读数')
    cli=Client(CENTER,token_file=TOKEN_FILE)
    center=Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        history={}
        for key,val in [('method',METHOD),('q','果色'),('q','物名末位')]:
            result=cli.request('/runs?'+urlencode({key:val,'limit':100}))
            history[val]=dict(total=result['total'],ids=[r['id'] for r in result['items']])
        if history[METHOD]['total']:
            raise ValueError('Already registered')
        save(OUT/'centre-search.json',history)
    work,origin,proof=inputs(cli)
    deps={p.name:file_sha(p) for p in (SCRIPT,Path(study.scoring.__file__))}
    if not (OUT/'registration.json').exists():
        plan=read(work/'protocol.json')
        policy=dict(rules=RULES,parent=proof,code=deps)
        plan.update(title='同层物名位置与答前位置对果色输出的预测增益',objective=RULES['question'],criteria=RULES['gate'],principle=RULES['methods'],
            hypothesis='After the full question, later blocks predict the final colour preference more accurately than name-terminal states.',
            alternatives='Prompt formatting, distance to output, readout alignment, calibrated organ priors; no direct source tracing.',
            analysis=dict(method_version=METHOD,selection=policy,code_sha256=digest(deps),scoring_sha256=digest(policy),required_artifact_roles=['questions','case_results','results','protocol','log','reproducibility','script']))
        validate_plan(plan)
        check=cli.preflight(plan)
        if not any(r['run_id']==origin and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
            raise ValueError('Native acquisition was not linked')
        save(OUT/'protocol.json',plan)
        save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','同一原场固定层与读法，区别物名阶段与完整提问后对最终十一色竞争的新增预测。',origin))
        shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    policy=read(OUT/'protocol.json')['analysis']['selection']
    if policy['parent']!=proof or policy['code']!=deps:
        raise ValueError('Frozen inputs changed')
    status='completed'
    try:
        with threadpool_limits(limits=4):
            score(work)
        msg='Reused 48 native shards. All registered position comparisons scored.'
    except Exception as exc:
        status='failed'
        msg=repr(exc)
        save(OUT/'conclusion.json',dict(status=status,error=msg))
    (OUT/'runtime.log').write_text(msg+'\n',encoding='utf8')
    files={'protocol.json':'protocol','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility',
        'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log'}
    for p in (SCRIPT,Path(study.scoring.__file__)):
        shutil.copyfile(p,OUT/p.name)
        files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items() if (OUT/n).is_file()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json',status,'同一属级划分下果色模型输出的同层双位置复核。')
    readback(center,OUT,RUN,receipt)
    print(status,receipt['receipt_sha256'],flush=True)
    if status!='completed':
        raise RuntimeError(msg)


if __name__=='__main__':
    main()
