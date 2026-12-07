"""Independent native readout and crossed-genus decision audit. CPU only."""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from plant_organ_crossed_b32 import OUT, BLOCKS, workloads, layers, read, save, lines


def verify():
    record=Path(read(OUT/'run-location.json')['record'])
    work=Path(read(record/'review.json')['scratch'])
    plan=read(record/'protocol.json')
    qs=lines(record/'questions.jsonl')
    res=lines(work/'case_results.jsonl')
    pairs=lines(work/'pair-predictions.jsonl')
    report=read(work/'conclusion.json')
    idx={q['case_id']:i for i,q in enumerate(qs)}
    assert len(set(idx))==len(qs) and list(idx)==[r['case_id'] for r in res]
    palette=plan['analysis']['selection']['choices']
    ids=sorted(set(sum(palette,[])))
    groups=[[ids.index(v) for v in g] for g in palette]
    gamma=layers.local.matrix('model.norm.weight')
    weight=layers.local.matrix('lm_head.weight',ids)
    eps=read(layers.MDL/'config.json')['rms_norm_eps']
    target=np.array([r['scores'] for r in res])
    target-=target.mean(1,keepdims=True)
    v=[]
    prefix={}
    for p in sorted(work.glob('fields-*.npz')):
        with np.load(p,allow_pickle=False) as d:
            for qid,pos,bits in zip(d['case_ids'].tolist(),d['sites'],d['hs']):
                assert idx[qid]==len(v) and pos.tolist()==qs[len(v)]['sites']
                prefix[qid]=hashlib.sha256(bits[:,0].tobytes()).digest()
                x=(bits[:,2].astype(np.uint32)<<16).view(np.float32).astype('d')
                x=x/np.sqrt(np.einsum('ij,ij->i',x,x)[:,None]/x.shape[1]+eps)
                logits=(x*gamma)@weight.T
                c=np.stack([logsumexp(logits[:,g],axis=1) for g in groups],axis=1)
                v.append(c-c.mean(1,keepdims=True))
    v=np.asarray(v)
    with np.load(work/'answer-readouts.npz',allow_pickle=False) as d:
        assert d['ids'].tolist()==list(idx) and np.array_equal(d['native'],target)
        readout_error=float(abs(d['scores']-v).max())
    _,_,old=workloads()
    training=lines(old/'questions.jsonl')
    by={(q['family_id'],q['part']):i for i,q in enumerate(training) if q['cohort']=='discovery' and q['mode']=='common'}
    key=sorted({g for g,p in by})
    assert len(key)==22
    train=np.array([[by[g,p] for p in ('flower','fruit')] for g in key])
    with np.load(old/'layer-colour-readouts.npz',allow_pickle=False) as d:
        xtr=np.diff(d['scores'][train,:,2,:],axis=1)[:,0]
        ytr=np.diff(d['original'][train],axis=1)[:,0]
    output_mean=ytr.mean(0)
    prediction_error=0.
    panel_errors={}
    for pair in pairs:
        a,b=map(idx.get,pair['ids'])
        assert prefix[pair['ids'][0]]==prefix[pair['ids'][1]]
        assert np.array_equal(target[b]-target[a],pair['actual'])
        assert qs[a]['part']=='flower' and qs[b]['part']=='fruit'
        label=pair['mode']+'-'+str(pair['frame'])
        for block in BLOCKS:
            tr=xtr[:,block+1]
            slope=np.linalg.lstsq((tr-tr.mean(0)).reshape(-1,1),(ytr-output_mean).ravel(),rcond=None)[0][0]
            predicted=output_mean+slope*(v[b,block+1]-v[a,block+1]-tr.mean(0))
            prediction_error=max(prediction_error,float(abs(predicted-pair['predictions'][str(block)]).max()))
            baseline=float(abs(output_mean-(target[b]-target[a])).mean())
            error=float(abs(predicted-(target[b]-target[a])).mean())
            panel_errors.setdefault((label,block),[]).append([baseline,error])
    assert len(panel_errors)==12
    passed=[]
    for (panel,block),losses in panel_errors.items():
        a,b=np.array(losses).T
        wins=int((b<a).sum())
        p=min(1.,12*binomtest(wins,int((a!=b).sum()),.5,alternative='greater').pvalue)
        cell=report['panels'][panel][str(block)]
        ok=bool(p<=.05 and b.mean()<=.9*a.mean())
        assert list(map(int,[wins,len(a)]))==[cell['wins'],cell['n']] and ok==cell['passed']
        assert abs(b.mean()-cell['mae'])<1e-10 and abs(p-cell['adjusted_p'])<1e-12
        passed.append(ok)
    for panel,c in report['behavior'].items():
        rows=[p for p in pairs if p['mode']+'-'+str(p['frame'])==panel]
        flags=np.array([[res[idx[k]]['eos'] and ('gray' if res[idx[k]]['output']=='grey' else res[idx[k]]['output']) in qs[idx[k]]['answers'] for k in r['ids']] for r in rows])
        assert flags.sum(0).tolist()==c['correct'] and int(flags.all(1).sum())==c['both']
    assert readout_error<1e-10 and prediction_error<1e-10
    out=dict(questions=len(qs),held_pairs=len(pairs),different_genera=len({p['genus'] for p in pairs}),native_readouts=v.size,
        max_raw_readout_error=readout_error,max_prediction_error=prediction_error,verified_predictions=len(pairs)*3,
        passed_cells=sum(passed),tested_cells=len(passed),verified_behavior_cells=len(report['behavior']),checked_prefix_pairs=len(pairs))
    save(OUT/'verification.json',out)
    print(out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        verify()
