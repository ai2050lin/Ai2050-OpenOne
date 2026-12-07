"""Transfer a previously frozen native B38 writer group to the no-report order crossover."""
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

import no_report_native_colour_order as crossover
import white_b38_colour_writers as writers
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                          file_sha,read,readback,save,validate_plan,write_questions)
from plant_organ_colour_communities import matrix
from white_source_shape_field_preflight import lines


HERE=Path(__file__).resolve().parent
OUT=HERE/'result/no_report_b38_order_writers_v1'
RUN='no-report-b38-order-writers-v1'
METHOD='no-report-b38-order-writers.v1'
RULE=('Previously frozen 8 original B38 writers to residual coordinate 629. Reuse all 96 no-report paired questions, '
      'always gray-or-white minus white-or-gray. First endpoint is the actual all-unit product difference dotted with '
      'the frozen down row, as FP64 local pre-rounding algebra. Estimate this with the same 8 unscaled contributions. '
      'Endpoint two is final grouped white-minus-gray margin difference. Per frame fit a single scalar slope and '
      'intercept on the old 16 discovery families only to predict this endpoint from the frozen group write. Evaluate '
      'the previously exposed 32 other families in each frame; do not filter errors or neutral decisions. For both '
      'endpoints require >=10% MAE improvement vs zero (local) or frame training mean (final), and vs median individual '
      'error of 32 equal-budget controls. For all 8 endpoint/frame/control comparisons use paired one-sided exact '
      'non-tie sign test p*8<=.05. Construct control groups on discovery only, seed 3730, same sign of down weight '
      'and close in ranks of RMS activation, RMS paired change, fraction |A|>=0.05, absolute down weight; require '
      'each mean rank mismatch <=.05. Controls use the same per-frame calibration for the final margin. Also report '
      'the old control sets and full-write margin baseline descriptively. Decompose actual native product differences '
      'using symmetric gate term, value term and explicitly retained BF16 rounding residual. This is a CPU measurement '
      'from final-site fields; no held family is an independent replication of the earlier behavioral observations.')


def matched_units(selected,down,act,delta):
    variables=np.stack([np.sqrt((act**2).mean(0)),np.sqrt((delta**2).mean(0)),
                        (abs(act)>=.05).mean(0),abs(down)],axis=1)
    ranks=rankdata(variables,axis=0)/len(down)
    pool=np.setdiff1d(np.arange(len(down)),selected)
    near=[]
    for i in selected:
        ids=pool[np.sign(down[pool])==np.sign(down[i])]
        d=((ranks[ids]-ranks[i])**2).sum(1)
        near.append(ids[np.lexsort((ids,d))[:32]])
    rng=np.random.default_rng(3730)
    controls=[]
    distances=[]
    for _ in range(32):
        group=[]
        for ids in near:
            group.append(int(rng.choice([x for x in ids if x not in group][:8])))
        controls.append(group)
        distances.append(abs(ranks[group]-ranks[selected]).mean(0).tolist())
    return controls,distances


def fit(train_x,train_y,x):
    mean=train_x.mean(0)
    xy=((train_x-mean)*(train_y-train_y.mean())[:,None]).sum(0)
    xx=((train_x-mean)**2).sum(0)
    slope=np.divide(xy,xx,out=np.zeros_like(xy),where=xx>0)
    return train_y.mean()+(x-mean)*slope


def main():
    checked_dir(OUT,64*2**20,operation='已冻结 B38 单元对无报告换序的贡献')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'));return
    loc=read(crossover.OUT/'run-location.json')
    folder=Path(read(Path(loc['record'])/'review.json')['scratch'])
    rec=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==read(folder/'server-receipt.json')['receipt_sha256']
    hashes={a['name']:a['sha256'] for a in rec['artifacts']}
    for n in ['protocol.json','questions.jsonl','matched-pairs.jsonl',*[f'fields-{k:03}.npz' for k in range(0,192,8)]]:
        assert file_sha(folder/n)==hashes[n]
    prev=writers.VERIFY(cli,writers.OUT,writers.RUN,['writer-freeze.json','protocol.json'])
    prior=read(writers.OUT/'writer-freeze.json')
    frozen=prior['masks']['8']
    plan=read(folder/'protocol.json')
    split=plan['analysis']['selection']['split']
    assert set(split['test'])==set(prior['test']) and set(split['fit'])==set(prior['fit'])
    spec=dict(rule=RULE,parents=[rec['receipt_sha256'],prev],selected=frozen['indices'],split=split,source_weights=frozen['weights'],
              coordinate=629,seed=3730,paired_impl=file_sha(Path(writers.__file__)))
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and cli.request('/runs?'+urlencode({'method':METHOD,'limit':1}))['total']==0
        plan.update(title='同一道无报告原题的既有 B38 八单元能否解释局部写入与选色变化',objective=RULE,criteria=RULE,
            principle='Frozen local parameter contributions and independently fitted output forecasts on order-swapped pairs.',
            alternatives='Distributed updates, gate/value cancellation, order and frame priors.',
            hypothesis='The eight original directed writers transfer to the no-report condition.',
            analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(spec),code_sha256=file_sha(Path(__file__)),
                required_artifact_roles=['questions','case_results','protocol','log','results','script','reproducibility']))
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(r['run_id']==loc['run_id'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','冻结旧八单元和新条件匹配法，分别检查参数局部写入和选词。',loc['run_id']))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    pairs=lines(folder/'matched-pairs.jsonl')
    index={s:(j,i) for j,p in enumerate(pairs) for i,s in enumerate(p['arms'])}
    buf=np.empty((len(pairs),2,3,17408),dtype=np.float64)
    seen=set()
    for p in sorted(folder.glob('fields-*.npz')):
        with np.load(p,allow_pickle=False) as z:
            for i,(s,v) in enumerate(zip(z['ids'].tolist(),z['b38_G_U_A'],strict=True)):
                j,k=index[s]
                assert s not in seen and pairs[j]['state_files'][k]==[p.name,i]
                buf[j,k]=(v.astype(np.uint32)<<16).view(np.float32)
                seen.add(s)
    assert set(index)==seen
    down=matrix('model.layers.38.mlp.down_proj.weight',[629])[0].astype('d')
    units=frozen['indices']
    assert np.array_equal(down[units],frozen['weights'])
    G,U,A=buf[:,:,0],buf[:,:,1],buf[:,:,2]
    gate=G*expit(G)
    delta=A[:,1]-A[:,0]
    full=delta@down
    train=np.array([r['cohort']=='fit' for r in pairs])
    controls,distances=matched_units(units,down,A[train].reshape(-1,len(down)),delta[train])
    quality=np.max(distances)<=.05
    save(OUT/'matched-controls.json',dict(selected=units,controls=controls,rank_gaps=distances,matched=bool(quality)))
    weighted=delta*down
    masks=[units,*controls,*frozen['controls']]
    partial=np.stack([weighted[:,s].sum(1) for s in masks],axis=1)
    term_g=(gate[:,1,units]-gate[:,0,units])*(U[:,0,units]+U[:,1,units])*.5*down[units]
    term_u=(U[:,1,units]-U[:,0,units])*(gate[:,0,units]+gate[:,1,units])*.5*down[units]
    rounding=weighted[:,units]-term_g-term_u
    y=np.array([r['contrast']['margin_change'] for r in pairs])
    result={}
    rows=[]
    for f in (0,1):
        frame=np.array([r['frame']==f for r in pairs])
        fit_idx=train&frame;test=(~train)&frame
        assert fit_idx.sum()==16 and test.sum()==32
        pred=fit(partial[fit_idx],y[fit_idx],partial)
        all_write=fit(full[fit_idx,None],y[fit_idx],full[:,None])[:,0]
        for name,target,est,base in [('local',full,partial,np.zeros(len(y))),('final',y,pred,np.full(len(y),y[fit_idx].mean()))]:
            err=abs(est-target[:,None])
            e=err[test,0]
            bc=abs(target[test]-base[test])
            ctrl=np.median(err[test,1:33],axis=1)
            zero,matched=[writers.paired(e,v,8) for v in (bc,ctrl)]
            result[f'{f}/{name}']=dict(candidate_mae=float(e.mean()),baseline_mae=float(bc.mean()),controls_mae=float(ctrl.mean()),
                old_controls_mae=float(np.median(err[test,33:],axis=1).mean()),baseline=zero,controls=matched,
                passed=bool(quality and zero['passed'] and matched['passed']))
        for j in np.flatnonzero(frame):
            p=pairs[j]
            rows.append(dict(family=p['family'],noun=p['noun'],frame=f,cohort=p['cohort'],arms=p['arms'],prompts=p['prompts'],native=p['state_files'],
                actual_margin_change=float(y[j]),margin_prediction=float(pred[j,0]),frame_mean=float(y[fit_idx].mean()),full_write_prediction=float(all_write[j]),
                native_full_write=float(full[j]),eight_write=float(partial[j,0]),down_weights=down[units].tolist(),units=units,
                per_unit=weighted[j,units].tolist(),gate_term=term_g[j].tolist(),up_term=term_u[j].tolist(),rounding=rounding[j].tolist(),
                matching_local_median_error=float(np.median(abs(partial[j,1:33]-full[j]))),
                matching_final_median_error=float(np.median(abs(pred[j,1:33]-y[j])))))
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(panels=result,current_match_quality=bool(quality),max_mean_rank_gap=float(np.max(distances)),
           passed=all(v['passed'] for v in result.values()),gpu_seconds=0,scope='Local algebra, observed endpoint prediction and native next-token preferences only.'))
    shutil.copyfile(folder/'questions.jsonl',OUT/'questions.jsonl')
    (OUT/'runtime.log').write_text('Read back native parent and old candidate. 96 paired G/U/product arrays aligned to question and original rows. CPU only.\n',encoding='utf8')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
           'runtime.log':'log','centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
           'matched-controls.json':'reproducibility'}
    for p in (Path(__file__),Path(writers.__file__)):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    receipt=cli.submit(RUN,OUT/'archive-files.json','completed','分别登记局部写入与最终选色，在两个问法保留真实逐题误差。')
    readback(center,OUT,RUN,receipt)
    print(receipt['receipt_sha256'],flush=True)


if __name__=='__main__':main()
