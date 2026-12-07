"""Discover a fixed sparse residual-coordinate readout and test its transfer to other genera."""
from collections import Counter
from pathlib import Path
import json
import shutil
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata,binomtest
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import plant_fruit_late_crossing as late
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=Path(__file__).resolve().parent
OUT=late.OUT.parent/'plant_colour_coordinate_transfer_v1'
RUN='plant-colour-coordinate-transfer-v1'
METHOD='plant-colour-coordinate-transfer.v1'
BLOCKS=(34,37,38)
BUDGET=(32,128)
RULE=('Use a single late block at a time, B34,37,38 after B33,36,37 at the last prompt token. Input is '
      'the old full residual and the measured update at K selected native residual coordinates. K=32 or 128 '
      'of 5120. Outcome is the next block-boundary eleven-colour centred score vector. This is compressed '
      'readout reconstruction, not a prediction without observing the block, or a neuron ablation. '
      'Select on the first 48 genera, common name and frame 0 only. For each coordinate score the inner '
      'product between its local normalized residual change times its static centred mean output row per '
      'colour and the true centred eleven-colour update, averaged over the 48 discovery prompts. Freeze '
      'the top positive-scoring K (coordinate index breaks ties) for all names and frames. Freeze 32 '
      'different control groups of the same size, greedily sampling among the eight closest unused '
      'noncandidate coordinates in quantile rank of discovery old activation RMS, update RMS and centred '
      'output-weight RMS. Technical match: absolute rank difference averaged over matched slots for each '
      'covariate at most 0.05 for each control. Before reading held fields save all masks, scores and '
      'split identifiers with hash. Compute synthetic h=old+masked measured update with exact RMS and '
      'group logsumexp. Reproduce old and new full-vector scores to 1e-9. No fitting on held cases, '
      'botanical references or outputs. Require per each of four held mode/frame panels of 48 other genera '
      '>=10% mean MAE reduction vs no update and vs median matched-control error per prompt. Exact paired '
      'one-sided sign test times 48 <=.05 in all eight comparisons per configuration. Separately report '
      'fraction of truly changed single-prompt reference sides recovered, false changes and lexical '
      'side effects on the other ten colour scores. Labels used only for evaluating boundary direction. '
      'Preserve all masks, raw vectors, counterexamples and original-token 3D links. Both cohorts previously opened.')


def groupscores(h,w,groups,eps):
    z=(h@w.T)/np.sqrt(np.mean(h*h,axis=-1,keepdims=True)+eps)
    s=np.stack([logsumexp(z[...,g],axis=-1) for g in groups],axis=-1)
    return s-s.mean(-1,keepdims=True)


def fields(work,qs,cohort):
    data=[];selected=[]
    for i in range(0,len(qs),8):
        batch=qs[i:i+8]
        use=[j for j,q in enumerate(batch) if q['cohort']==cohort and (cohort!='fit' or (q['mode'],q['frame'])==('common',0))]
        if not use:continue
        with np.load(work/f'fields-{i//8:02}.npz',allow_pickle=False) as f:
            assert f['case_ids'].tolist()==[q['case_id'] for q in batch] and f['sites'].tolist()==[q['sites'] for q in batch]
            # States are indexed by boundary, i.e. an update at B34 uses hs[34] and hs[35].
            bits=f['hs'][use][:,[34,35,37,38,39],2]
            data.extend(late.parent.organ.parent.layers.local.unpack(bits))
        selected.extend(i+j for j in use)
    return np.stack(data),selected


def make_masks(h,hn,w,groups,group_rows,eps,block):
    delta=hn-h
    before=groupscores(h,w,groups,eps);after=groupscores(hn,w,groups,eps)
    u=delta/np.sqrt((h*h).mean(1,keepdims=True)+eps)
    scores=((after-before)@group_rows*u).mean(0)
    features=np.array([np.sqrt((h*h).mean(0)),np.sqrt((delta*delta).mean(0)),np.sqrt((group_rows**2).mean(0))]).T
    ranks=rankdata(features,axis=0)/len(scores)
    order=np.lexsort((np.arange(len(scores)),-scores))
    result={}
    for k in BUDGET:
        selected=order[:k];assert scores[selected[-1]]>0
        other=np.setdiff1d(np.arange(len(scores)),selected);tree=cKDTree(ranks[other])
        near=other[tree.query(ranks[selected],k=k+8)[1]]
        rng=np.random.default_rng(72_600+block*1000+k);controls=[];quality=[]
        for _ in range(32):
            used=set();ids=[]
            for neighbors in near:
                next_ids=[]
                for j in neighbors:
                    if int(j) not in used:next_ids.append(int(j))
                    if len(next_ids)==8:break
                chosen=int(rng.choice(next_ids));ids.append(chosen);used.add(chosen)
            assert len(used)==k and used.isdisjoint(selected.tolist())
            quality.append(abs(ranks[selected]-ranks[ids]).mean(0).tolist());controls.append(ids)
        assert len({tuple(sorted(v)) for v in controls})==32
        result[str(k)]=dict(coords=selected.tolist(),discovery_scores=scores[selected].tolist(),controls=controls,
                            rank_mismatch=quality,matched=bool(np.max(quality)<=.05))
    return result


def sparse_score(h,delta,old_d2,old_proj,mask,w,groups,eps):
    ix=np.asarray(mask)
    dh=delta[:,ix];before=h[:,ix]
    # Squared norm of the hybrid state computed without using held coordinates outside the mask.
    den=np.sqrt(old_d2+((2*before+dh)*dh).sum(1,keepdims=True)/h.shape[1]+eps)
    z=(old_proj+dh@w[:,ix].T)/den
    v=np.stack([logsumexp(z[:,g],axis=1) for g in groups],axis=1)
    return v-v.mean(1,keepdims=True)


def compare(error,base):
    nz=np.abs(base-error)>1e-12;wins=int(((error<base)&nz).sum());n=int(nz.sum())
    p=min(1.,48*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
    gain=float(1-error.mean()/base.mean()) if base.mean()>0 else None
    return dict(gain=gain,wins=wins,non_ties=n,adjusted_p=p,baseline_mae=float(base.mean()),passed=bool(gain is not None and gain>=.1 and p<=.05))


def compute(work,log):
    qs=lines(work/'questions.jsonl')
    opts=read(work/'protocol.json')['analysis']['selection']['choices']
    colors=late.parent.organ.parent.layers.COLORS
    ids=sorted(set(sum(opts,[])));groups=[[ids.index(t) for t in g] for g in opts]
    local=late.parent.organ.parent.layers.local
    w=local.matrix('lm_head.weight',ids)*local.matrix('model.norm.weight')
    group_rows=np.stack([w[g].mean(0) for g in groups])
    group_rows-=group_rows.mean(0)
    eps=read(late.parent.organ.parent.MDL/'config.json')['rms_norm_eps']
    mapping={34:(0,1),37:(2,3),38:(3,4)}
    train,fit=fields(work,qs,'fit')
    assert len(fit)==len({qs[i]['family_id'] for i in fit})==48
    masks={str(b):make_masks(train[:,a],train[:,j],w,groups,group_rows,eps,b) for b,(a,j) in mapping.items()}
    freeze=dict(discovery_ids=[qs[i]['case_id'] for i in fit],candidate_sets=masks)
    lock=OUT/'candidate-freeze.json'
    if lock.exists():assert read(lock)==freeze
    else:save(lock,freeze)
    frozen=file_sha(lock);log('候选和匹配对照均已冻结 '+frozen)
    del train
    held,indices=fields(work,qs,'held')
    assert len(indices)==192 and not {qs[i]['family_id'] for i in fit}&{qs[i]['family_id'] for i in indices}
    with np.load(work/'site-colour-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in qs]
        archived=f['scores'][indices][:,[34,35,37,38,39],2]
    measurements=groupscores(held,w,groups,eps)
    maxerr=float(abs(measurements-archived).max());assert maxerr<1e-9
    rows=[dict(id=qs[i]['case_id'],genus=qs[i]['family_id'],display=qs[i]['display'],frame=qs[i]['frame'],
               mode=qs[i]['mode'],position=qs[i]['sites'][2],token=qs[i]['input_ids'][qs[i]['sites'][2]],refs=qs[i]['answers'],blocks={}) for i in indices]
    summary={}
    for b,(left,right) in mapping.items():
        h=held[:,left];dh=held[:,right]-h;old_d2=(h*h).mean(1,keepdims=True);old_proj=h@w.T
        a=measurements[:,left];z=measurements[:,right]
        base=abs(a-z).mean(1)
        for budget in BUDGET:
            m=masks[str(b)][str(budget)]
            calc=lambda g:sparse_score(h,dh,old_d2,old_proj,g,w,groups,eps)
            s=calc(m['coords'])
            hybrid=h[0].copy();hybrid[m['coords']]+=dh[0,m['coords']]
            np.testing.assert_allclose(s[0],groupscores(hybrid[None,:],w,groups,eps)[0],atol=1e-9,rtol=0)
            candidates=abs(s-z).mean(1)
            controls=np.stack([calc(g) for g in m['controls']])
            random_loss=np.median(abs(controls-z).mean(2),axis=0)
            key=f'B{b}/{budget}';panels={};boundary=Counter()
            for mode in ('common','latin'):
                for frame in (0,1):
                    idx=np.array([i for i,r in enumerate(rows) if (r['mode'],r['frame'])==(mode,frame)])
                    assert len(idx)==48
                    er=candidates[idx];c=compare(er,base[idx]);t=compare(er,random_loss[idx])
                    panels[f'{mode}/{frame}']=dict(mae=float(er.mean()),no_update=c,matched_random=t,passed=bool(c['passed'] and t['passed'] and m['matched']))
            for i,r in enumerate(rows):
                ref=np.array([c in r['refs'] for c in colors])
                def side(v):
                    gap=late.contrast(v,ref)
                    return int(np.sign(gap)) if abs(gap)>1e-9 else 0
                old,real,sub=map(side,(a[i],z[i],s[i]))
                change=old!=real
                boundary['actual_flip']+=int(change);boundary['recovered']+=int(change and sub==real)
                boundary['false_flip']+=int(not change and sub!=real);boundary['stable']+=int(not change)
                r['blocks'][key]=dict(before=a[i].tolist(),after=z[i].tolist(),subset=s[i].tolist(),mae=float(candidates[i]),
                        no_update=float(base[i]),matched_median=float(random_loss[i]),colour_errors=abs(s[i]-z[i]).tolist())
            summary[key]=dict(panels=panels,matched=m['matched'],max_mean_rank_mismatch=float(np.max(m['rank_mismatch'])),
                              passed=all(p['passed'] for p in panels.values()),boundary=dict(boundary))
            log(f'CPU 已评分 {key}，48 个复核属、四个面板。')
    assert file_sha(lock)==frozen
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(summary=summary,held_prompts=len(rows),train_genera=len(fit),held_genera=48,
                                     code_basis='native residual coordinates, not MLP units',error=maxerr,freeze=frozen,gpu_seconds=0))
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=(HERE/'fruit_coordinate_replay.html').read_text(encoding='utf8')
    indices_by_key={f'B{b}/{k}':masks[str(b)][str(k)]['coords'] for b in BLOCKS for k in BUDGET}
    payload=json.dumps(dict(rows=rows,colors=colors,coordinates=indices_by_key,limit=max(abs(v) for r in rows for val in r['blocks'].values() for k in ('before','after','subset') for v in val[k])),ensure_ascii=False)
    (OUT/'coordinate-3d.html').write_text(template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',payload.replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,96*2**20,operation='未见属上的原生坐标稀疏读出')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=late.parent.earlier.verify(cli,late.OUT,late.RUN,['case_results.jsonl','conclusion.json','protocol.json'])
    work,rid,proof=late.name_archive.inputs(cli)
    paths=[Path(__file__),HERE/'fruit_coordinate_replay.html']
    deps={p.name:file_sha(p) for p in paths};spec=dict(rule=RULE,parents=[receipt,proof],code=deps)
    if not (OUT/'registration.json').is_file():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        p=read(work/'protocol.json')
        p.update(title='原生残差坐标能否在另一组植物属还原晚层色词更新',objective=RULE,criteria=RULE,principle='Mask only selected measured residual updates and compare exact output scoring with energy-matched control sets.',
                 hypothesis='A small common coordinate set predicts colour-score updates across distinct plant names better than comparable unrelated coordinates.',
                 alternatives='Large nonspecific state changes, lexical and family priors, distributed or rotated readout directions.',
                 analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(deps),scoring_sha256=digest(spec),required_artifact_roles=['questions','case_results','results','script','protocol','log','reproducibility']))
        validate_plan(p);c=cli.preflight(p);assert any(x['run_id']==rid and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',c);save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','冻结真实坐标、匹配频幅对照与留出组，测整组十一色重建。',rid))
    assert read(OUT/'protocol.json')['analysis']['selection']==spec
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    with (OUT/'runtime.log').open('a',encoding='utf8') as f:
        def log(s):print(s,file=f,flush=True);print(s,flush=True)
        log('CPU 从第一属组发现坐标，第二属组保留用于冻结后的复算。')
        try:
            with threadpool_limits(limits=3):compute(work,log)
        except Exception as exc:
            status='failed';log(repr(exc));save(OUT/'conclusion.json',dict(status=status,error=repr(exc)))
    files={'registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility','candidate-freeze.json':'reproducibility',
           'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','coordinate-3d.html':'derived','conclusion.json':'results','runtime.log':'log'}
    for p in paths:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==Path(__file__) else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items() if (OUT/n).is_file()]))
    r=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json',status,'保留所有坐标、匹配对照、每题数值与负结果。')
    readback(center,OUT,RUN,r);print(status,r['receipt_sha256'],flush=True)
    if status=='failed':raise RuntimeError(read(OUT/'conclusion.json'))


if __name__=='__main__':
    main()
