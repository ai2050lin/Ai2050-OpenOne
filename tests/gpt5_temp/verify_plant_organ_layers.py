"""Independently reconstruct all layer readouts, cross-validation windows and held-genus tests."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from plant_organ_colour_layers import OUT, SITES, local, read, save, lines


def verify():
    record=Path(read(OUT/'run-location.json')['record'])
    work=Path(read(record/'review.json')['scratch'])
    report=read(work/'conclusion.json')
    qs=lines(work/'questions.jsonl') if (work/'questions.jsonl').is_file() else lines(record/'questions.jsonl')
    outputs=lines(work/'case_results.jsonl')
    archive={r['case_id']:r for r in lines(local.SRC/'case_results.jsonl')}
    assert [r['case_id'] for r in qs]==[r['case_id'] for r in outputs]
    cells={(q['family_id'],q['mode'],q['part']):i for i,q in enumerate(qs)}
    y=np.array([r['scores'] for r in outputs])
    y-=y.mean(1,keepdims=True)
    palette=read(record/'protocol.json')['analysis']['selection']['choices']
    tokids=sorted(set(sum(palette,[])))
    w=local.matrix('lm_head.weight',tokids)
    gamma=local.matrix('model.norm.weight')
    eps=read(local.MDL/'config.json')['rms_norm_eps']
    refs=[np.array([tokids.index(t) for t in g]) for g in palette]
    vs=[]
    prefixes={}
    for p in sorted(work.glob('fields-*.npz')):
        with np.load(p,allow_pickle=False) as f:
            ids=f['case_ids'].tolist()
            hs=f['hs']
            assert hs.shape==(8,41,3,5120)
            assert ids==[q['case_id'] for q in qs[len(vs):len(vs)+len(ids)]]
            for case,raw,locations in zip(ids,hs,f['sites']):
                assert qs[len(vs)]['sites']==locations.tolist()
                x=(raw.astype(np.uint32)<<16).view(np.float32).astype('d')
                norm=np.sqrt((x*x).sum(-1,keepdims=True)/x.shape[-1]+eps)
                z=((x/norm)*gamma)@w.T
                v=np.stack([logsumexp(z[...,g],axis=-1) for g in refs],axis=-1)
                vs.append(v-v.mean(-1,keepdims=True))
                prefixes[case]=hashlib.sha256(raw[:,0].tobytes()).hexdigest()
    vs=np.asarray(vs)
    with np.load(work/'layer-colour-readouts.npz') as f:
        assert f['ids'].tolist()==[r['case_id'] for r in qs]
        assert np.array_equal(f['original'],y)
        score_error=float(np.abs(f['scores']-vs).max())
    assert score_error<1e-10
    genus={}
    for cohort in ('discovery','held'):
        genus[cohort]=sorted({q['family_id'] for q in qs if q['cohort']==cohort})
        assert len(genus[cohort])==22
    assert set(genus['discovery']).isdisjoint(genus['held'])
    equal=0
    def paired(cohort,mode):
        nonlocal equal
        idx=np.array([[cells[g,mode,k] for k in ('flower','fruit')] for g in genus[cohort]])
        for i,j in idx:
            a,b=(qs[k] for k in (i,j))
            assert len(a['input_ids'])==len(b['input_ids'])
            assert [t for t,(s,v) in enumerate(zip(a['input_ids'],b['input_ids'])) if s!=v]==[a['sites'][1]]
            equal+=prefixes[a['case_id']]==prefixes[b['case_id']]
        return vs[idx[:,1]]-vs[idx[:,0]],y[idx[:,1]]-y[idx[:,0]]
    data={(cohort,m):paired(cohort,m) for cohort in genus for m in ('common','latin')}
    hist=np.array([archive[q['case_id']]['color_scores'] for q in qs])
    hist-=hist.mean(1,keepdims=True)
    first=sum(r['top']==archive[r['case_id']]['first_token_id'] for r in outputs)
    hist_error=float(np.abs(hist-y).max())
    assert first==report['original_first_matches'] and equal==report['prefix_equal_pairs'] and hist_error==report['original_max_score_error']
    cal=equal==88 and first>=.98*176 and hist_error<=.51
    assert cal==report['calibrated']
    def predict(train,target,test):
        per_colour=train.mean(0)
        design=(train-per_colour).ravel()[:,None]
        outcome=(target-target.mean(0)).ravel()
        slope=np.linalg.lstsq(design,outcome,rcond=None)[0][0] if np.linalg.norm(design)>1e-8 else 0.
        return target.mean(0)+slope*(test-per_colour)
    xtr,ytr=data['discovery','common']
    frozen=read(work/'discovery-windows.json')
    per_genus=[]
    mae_error=0.
    for s,site in enumerate(SITES):
        sc=report['sites'][site]
        assert sc['discovery_cv']==frozen[site]['discovery_cv']
        assert sc['frozen_start_hs']==frozen[site]['frozen_start_hs']
        ok=[]
        for l,stats in enumerate(sc['discovery_cv']):
            preds=[]
            priors=[]
            for i in range(22):
                tr=np.arange(22)!=i
                preds.append(predict(xtr[tr,l,s],ytr[tr],xtr[i,l,s]))
                priors.append(ytr[tr].mean(0))
            d=np.abs(np.array(preds)-ytr).mean()
            prior=np.abs(np.array(priors)-ytr).mean()
            mae_error=max(mae_error,abs(d-stats['mae']),abs(prior-stats['mean']))
            ok.append(d<=.9*prior)
        start=next((j for j in range(39) if all(ok[j:j+3])),None)
        assert start==sc['frozen_start_hs']
        verified_cells=[]
        for mode,curve in sc['held'].items():
            xh,yh=data['held',mode]
            e0=np.abs(ytr.mean(0)-yh).mean(1)
            for l,stats in enumerate(curve):
                preds=predict(xtr[:,l,s],ytr,xh[:,l,s])
                e=np.abs(preds-yh).mean(1)
                delta=e0-e
                # At the input embedding and at identical pre-cue states the
                # mathematical predictor can be exactly constant. The native program's
                # sign tie convention uses its own float operations; audit the decision
                # and all nondegenerate counts without promoting rounding-only ties.
                n=(delta!=0).sum()
                p=min(1.,12*binomtest((delta>0).sum(),n,.5,alternative='greater').pvalue) if n else 1.
                passed=e.mean()<=.9*e0.mean() and p<=.05
                mae_error=max(mae_error,abs(e.mean()-stats['mae']),abs(e0.mean()-stats['mean']))
                assert bool(passed)==stats['passed']
                if np.min(np.abs(delta))>1e-10:
                    assert stats['wins']==(delta>0).sum() and abs(stats['adjusted_p']-p)<1e-12
                if start is not None and start<=l<start+3:
                    verified_cells.append(passed)
                    per_genus.extend(dict(genus=g,mode=mode,site=site,hs=l,block=l-1,
                        prior_mae=float(e0[i]),layer_mae=float(e[i]),observed_shift=yh[i].tolist(),predicted_shift=preds[i].tolist())
                        for i,g in enumerate(genus['held']))
        assert bool(cal and start is not None and all(verified_cells))==sc['passed']
    assert mae_error<1e-10
    out=dict(raw_shape=list(vs.shape),readout_numbers=int(vs.size),aligned_prefix_pairs=equal,raw_first_matches=first,
        max_historical_difference=hist_error,max_readout_difference=score_error,max_mae_difference=mae_error,
        discovery_layer_cells=3*41,held_layer_cells=2*3*41,checked_pairwise_forecasts=len(per_genus),
        peak_shared_memory_bytes=max((x.get('shared_gpu_bytes',0) for x in
            [json.loads(l) for l in (work/'output.log').read_text(encoding='utf8').splitlines() if l.startswith('{"stage":')]),default=0))
    local.write_jsonl(OUT/'held-genus-window-predictions.jsonl',per_genus)
    save(OUT/'verification.json',out)
    print(out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        verify()
