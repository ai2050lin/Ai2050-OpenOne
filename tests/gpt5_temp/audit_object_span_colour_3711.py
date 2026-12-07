"""Recompute the published scores, frozen prediction and control effects from retained raw bytes."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'tests/gpt5/result/object_span_colour_mediation_v1'
def load(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]

record=Path(load(P/'run-location.json')['record'])
work=Path(load(record/'review.json')['scratch'])
d=load(P/'protocol.json')['analysis']['selection']
summary=load(work/'conclusion.json')
qs={q['case_id']:q for q in rows(P/'questions.jsonl')}
results={r['case_id']:r for r in rows(work/'case_results.jsonl')}
colours=load(ROOT/'tests/gpt5/result/object_span_colour_transfer_v2/conclusion.json')['colours']
seen=set()
max_score_error=0.
max_pred_error=0.
max_center=0.
first_matches=0
restore_rows=0
examples=[]
for file in sorted(work.glob('native-*.npz')):
    with np.load(file,allow_pickle=False) as archive:
        ids=archive['ids'].tolist()
        assert seen.isdisjoint(ids)
        seen.update(ids)
        raw={}
        for arm in ('clean','blocked','control','restored','rescue','rescue_control'):
            bits=archive[arm]
            logits=(bits.astype('uint32')<<16).view('float32').astype('float64')
            scores=np.stack([logsumexp(logits[:,group],axis=1) for group in d['choices']],axis=1)
            tops=logits.argmax(1)
            assert all(results[case]['arms'][arm]['top']==int(i) for case,i in zip(ids,tops))
            target=np.array([results[case]['arms'][arm]['scores'] for case in ids])
            max_score_error=max(max_score_error,float(abs(scores-target).max()))
            raw[arm]=scores
            if arm=='clean':
                centered=scores-scores.mean(1,keepdims=True)
                for case,vec,i in zip(ids,centered,tops):
                    first_matches+=int(qs[case]['archived_first']==i)
                    max_center=max(max_center,float(abs(vec-qs[case]['archived_centered']).max()))
        assert np.array_equal(archive['clean'],archive['restored'])
        restore_rows+=len(ids)
        fits=np.broadcast_to(np.array(d['output_center']),(len(ids),11)).copy()
        for ix,h in enumerate(d['heads']):
            fits+=h['gain']*(archive['writes'][:,ix]-np.array(d['centers'][ix]))
        max_pred_error=max(max_pred_error,float(abs(fits-np.array([results[c]['prediction'] for c in ids])).max()))
        for ix,case in enumerate(ids):
            q=qs[case]
            if q['noun'] in ('banana','spinach','rock','wig','school bus','owl','boulder'):
                examples.append(dict(noun=q['noun'],frame=q['frame'],photo_mode=q['expected'],
                    native_pool=colours[int(raw['clean'][ix].argmax())],native_first=next((c for c,s in zip(colours,d['choices']) if results[case]['arms']['clean']['top'] in s),'other'),
                    predicted=colours[int(fits[ix].argmax())],blocked_pool=colours[int(raw['blocked'][ix].argmax())]))
assert max_score_error<1e-10 and max_pred_error<1e-10 and first_matches==summary['same_original_first']
assert max_center==summary['max_centered_logit_error'] and len(seen)==restore_rows==len(results)==176
for frame in (0,1):
    eligible=[r for r in results.values() if r['frame']==frame]
    true=np.array([r['arms']['clean']['scores'] for r in eligible])
    pred=np.array([r['prediction'] for r in eligible])
    pan=summary['predictions'][str(frame)]
    assert (true.argmax(1)==pred.argmax(1)).sum()==pan['model_pool_hits']
    assert abs(np.abs(true-true.mean(1,keepdims=True)-pred).mean()-pan['mae'])<1e-10
    for colour in ('green','gray'):
        k=colours.index(colour)
        for metric in ('source','rescue'):
            ds=[]
            for row in eligible:
                if row['reference']!=colour:
                    continue
                norms=[v for key,v in row['local_doses'].items() if key!='rescue' or metric=='rescue']
                if any(a<.01 or abs(b-1)>.1 or abs(c)>.15 for a,b,c in norms):
                    continue
                arms=row['arms']
                comp=np.array(arms['clean']['scores'])
                comp[k]=-np.inf
                j=comp.argmax()
                a,b=('control','blocked') if metric=='source' else ('rescue','rescue_control')
                delta=np.array(arms[a]['scores'])-arms[b]['scores']
                ds.append(delta[k]-delta[j])
            cell=summary['cells'][f'{colour}-{frame}'][metric]
            assert len(ds)==cell['matched'] and abs(np.median(ds)-cell['matched_median'])<1e-10
            counted=np.array(ds)
            p=min(1.,8*binomtest((counted>0).sum(),np.count_nonzero(counted),.5,alternative='greater').pvalue)
            assert p==cell['adjusted_p']
out=dict(rows=len(seen),native_file_count=len(list(work.glob('native-*.npz'))),same_first_vs_archive=first_matches,
    max_score_recomputation_error=max_score_error,max_prediction_recomputation_error=max_pred_error,
    restored_vocabulary_rows=restore_rows,checked_causal_cells=8,examples=examples)
(P/'local-verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
