"""Recompute paired predictions, verify both original fields and render the local replay."""
import base64
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from b29_cache_review import PAGE
from early_fine_predict import FORMS
from request_delta_history import D, EARLY, NATIVE, ROOT, TARGET, file_sha, read, save
from request_delta_predict import CONTROLS, design, floats
from unaided_colour_memory import lines


def directions(rows, form):
    def score(row):
        s = row['scores']
        return np.logaddexp(s['lower'], s['title']) if form == 'pooled' else np.asarray(s[form])
    y = np.stack([score(row) for row in rows])
    y -= y.mean(axis=1, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)


def review():
    rs = lines(D/'case_results.jsonl')
    by = {r['case_id']: r for r in rs}
    old = {r['case_id']: r for r in lines(EARLY/'case_results.jsonl')}
    logs = {r['case_id']: r for r in lines(TARGET/'case_results.jsonl') if r['panel'] == 'request'}
    mat = read(D/'material.json')
    table = mat['table']
    capture = read(D/'capture.json')
    seal = read(D/'forecast-seal.json')
    assert len(by) == len(rs) == 416 and set(by) == set(old)
    for key, r in by.items():
        assert all(r[f] == old[key][f] for f in ('input_ids','prompt','output','generated','sites'))
        r['origin'] = capture['index'].get(key)
    assert file_sha(D/'forecasts.jsonl') == seal['forecast']
    ids, fit, grams, idx = design()
    held = [ids[i] for i in idx]
    assert held == seal['held'] and [ids[i] for i in fit] == seal['fit']
    forecast = {(r['form'], r['id']): r for r in lines(D/'forecasts.jsonl')}
    con = read(D/'conclusion.json')
    maxerr = 0.
    count = 0
    for form in FORMS:
        def changes(keys):
            arms = [directions([logs[table[k]['cases'][a]] for k in keys], form) for a in ('color','shape')]
            return arms[0] - arms[1]
        Y = changes(seal['fit'])
        obs = changes(held)
        mu = Y.mean(0)
        estimates = {'offset': np.tile(mu, (len(held), 1))}
        for m in (*CONTROLS[1:], 'delta', 'paired'):
            K = grams[m]
            eig, basis = np.linalg.eigh(K[fit])
            coef = basis @ ((basis.T @ (Y-mu)) / (1+eig)[:,None])
            estimates[m] = K[idx] @ coef + mu
            if m == 'paired':
                baseline = grams['base'][idx] @ coef / 2 + mu
                flow = grams['delta'][idx] @ coef / 2
        errors = defaultdict(list)
        for j,k in enumerate(held):
            row = forecast[form,k]
            want = {m: values[j] for m,values in estimates.items()}
            if row['wrong']:
                peer = row['wrong']
                assert peer != k and all(table[peer][f] == table[k][f] for f in ('category','end_token')) and table[peer]['site'][-1] == table[k]['site'][-1]
                want['wrong'] = baseline[j] + flow[held.index(peer)]
            assert set(want) == set(row['predictions'])
            expr = [by[table[k]['cases'][a]]['metrics'][form] for a in ('color','shape')]
            assert expr[0] == expr[1] and np.allclose(expr[0]['actual'], obs[j])
            for m,values in want.items():
                err = float(np.mean((obs[j]-values)**2))
                dev = max(np.max(np.abs(values-row['predictions'][m])), abs(err-expr[0]['mse'][m]))
                assert dev < 1e-11, (form,k,m,dev)
                maxerr = max(maxerr,float(dev))
                count += 1
                errors[m].append(err)
        for m, comp in con['forms'][form]['controls'].items():
            assert abs(np.mean(errors[m])-comp['control_mse']) < 1e-12
    samples = [next(r['case_id'] for r in rs if r['noun']==name and not r['frame'] and r['arm']==arm)
               for name,arm in [('butter','color'),('wheel','shape'),('polar bear','color')]]
    samples += [next(r['case_id'] for r in rs if r['metrics'] and not r['wrong_identity']),
                next(r['case_id'] for r in rs if r['frame']),next(r['case_id'] for r in rs if not r['frame'] and not r['metrics'])]
    raw = {}
    span = [0.,0.]
    anchors = {}
    groups = defaultdict(list)
    for key, p in capture['index'].items():
        groups[p['source']].append((key,p))
    checked = 0
    with np.load(D/'paired-fields.npz') as local:
        assert ids == local['ids'].tolist()
        values = {a:local[a] for a in ('color','shape')}
        for src, items in groups.items():
            with np.load(NATIVE/src) as parent:
                for key,p in items:
                    r = by[key]
                    assert key == parent['ids'][p['row']] and p['site'] == len(r['input_ids'])-1
                    assert p['token'] == r['input_ids'][-1] and np.array_equal(parent['after20'][p['row'],3],values[r['arm']][ids.index(r['id'])])
                    checked += 5120
        for i,k in enumerate(ids):
            raw[k] = {a: base64.b64encode(v[i].astype('<u2').tobytes()).decode('ascii') for a,v in values.items()}
            c,s = [floats(values[a][i]) for a in ('color','shape')]
            for v in (c,s,c-s):
                span = [min(span[0],float(v.min())), max(span[1],float(v.max()))]
            for key in samples:
                if by[key]['shared_field'] == k:
                    anchors[key] = {str(j):dict(color=c[j],shape=s[j],delta=c[j]-s[j]) for j in (0,401,5119)}
    save(D/'view-check.json', dict(page=PAGE,samples=samples,anchors=anchors))
    save(D/'lookup.json', [dict(name=r['noun'],id=r['case_id'],measured=True) for r in rs])
    scores = [x for r in rs if r['metrics'] for m in r['metrics'].values() for f in ('actual','predicted','offset','baseline','wrong') for x in (m[f] or [])]
    data = json.dumps(dict(rows=rs,raw=raw,words=mat['words'],score_range=[min(scores)-.005,max(scores)+.005],
                           raw_range=[span[0]-.01,span[1]+.01]),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib = ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page = Path(__file__).with_name('request_delta_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    (D/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    result = dict(rows=len(by),pairs=len(ids),held=len(held),native_coordinates=checked,early_coordinates=capture['early_coordinate_checks'],
                  prediction_checks=count,max_error=maxerr,forms=list(FORMS))
    save(D/'validation.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    review()
