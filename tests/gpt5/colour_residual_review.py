"""Independently reconstruct the family means, fitted slopes and held predictions."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from colour_word_residual import OUT, PARENT, lines, read, save
from colour_community_fields import bits
from colour_factor_view import pack

PAGE = '物品原值-3D.html'


def review():
    cases = {q['case_id']: q for q in lines(OUT/'case_results.jsonl')}
    edges = lines(PARENT/'pairs.jsonl')
    scores = {e['id']: e for e in lines(OUT/'residual-edges.jsonl')}
    fit = read(OUT/'fit.json')
    with np.load(OUT/'native.npz') as z:
        ids, native = z['ids'].tolist(), z['a']
    index = {k: i for i, k in enumerate(ids)}
    assert len(ids) == len(cases) == 1152 and native.shape == (1152, 17408)
    a = bits(native)
    with np.load(OUT/'held-means.npz') as z:
        bank = dict(zip(z['keys'].tolist(), z['means']))
    cells = defaultdict(lambda: defaultdict(list))
    for k, q in cases.items():
        if q['stage'] == 'discovery':
            frame, token = 'w'+str(q['frame']), 't'+str(q['first_token_id'])
            for label in (frame+'/'+token, token, frame):
                cells[label][q['family_id']].append(index[k])

    @lru_cache(maxsize=None)
    def mean(key, excluded):
        groups = [a[ix].mean(axis=0, dtype=np.float64) for fam, ix in cells[key].items() if fam != excluded]
        return np.mean(groups, axis=0), len(groups)

    mu = {}
    for k, q in cases.items():
        frame, token = 'w'+str(q['frame']), 't'+str(q['first_token_id'])
        exc = q['family_id'] if q['stage'] == 'discovery' else None
        key = next(s for s in (frame+'/'+token, token, frame) if len(set(cells[s])-{exc}) >= 4)
        mu[k], n = mean(key, exc)
        assert (key, n, exc) == (q['mean']['key'], q['mean']['n'], q['mean']['excluded'])
        if exc is None:
            np.testing.assert_allclose(mu[k], bank[key], rtol=0, atol=1e-11)
    counts = Counter((q['frame'],q['first_token_id']) for q in cases.values() if q['stage']=='discovery')
    train_families = {q['family_id'] for q in cases.values() if q['stage']=='discovery'}
    held_families = {q['family_id'] for q in cases.values() if q['stage']=='confirm'}
    assert len(train_families)==len(held_families)==24 and train_families.isdisjoint(held_families)
    tags = {(q['family_id'], q['frame'], q['i'], q['j']):q['first_token_id'] for q in cases.values() if q['stage']=='discovery'}
    for perm in fit['shuffles']:
        assert set(perm)==set(perm.values())==train_families and all(k!=v for k,v in perm.items())
        assert Counter((w,tags[perm[f],w,i,j]) for f,w,i,j in tags)==counts
    by = {(e['family'],e['genus_index'],e['frame']):e['ids'] for e in edges}

    def fields(keys):
        l, r = keys
        raw = a[index[r]].astype('f8') - a[index[l]]
        component = mu[r] - mu[l]
        return raw, component, raw-component

    def sources(e):
        f, g = e['family'], e['genus_index']
        return [by[f, genus, w] for genus in (g,1-g) for w in (0,1)]

    train = [e for e in edges if e['stage']=='discovery' and e['frame'] in (2,3)]
    y = np.concatenate([fields(e['ids'])[2] for e in train])
    slopes = {}
    for i, name in ((0,'own'), (2,'peer')):
        x = np.concatenate([np.mean([fields(k)[2] for k in sources(e)[i:i+2]],axis=0) for e in train])
        slopes[name] = float(np.clip(np.linalg.lstsq(x[:,None],y,rcond=None)[0][0],0,1.5))
        assert abs(slopes[name]-fit['coefficients']['genuine'][name])<1e-12
    assert len(train)==96 and len(scores)==192
    max_error = 0.
    for e in scores.values():
        keys = sources(e)
        whole, component, residual = fields(e['ids'])
        zs = [fields(k) for k in keys]
        vo,vp = [np.mean([z[2] for z in zs[i:i+2]],axis=0) for i in (0,2)]
        co,cp = [np.mean([z[1] for z in zs[i:i+2]],axis=0) for i in (0,2)]
        o,p = vo*fit['coefficients']['genuine']['own'],vp*fit['coefficients']['genuine']['peer']
        zero = np.zeros_like(o)
        arms = [(residual, {'own':o,'peer':p,'own_raw':vo,'peer_raw':vp,'zero':zero}),
                (whole,{'total_own':component+o,'total_peer':component+p,'mean_only':component}),
                (component,{'mean_transfer_own':co,'mean_transfer_peer':cp,'mean_transfer_zero':zero})]
        for target, predictions in arms:
            for name, predicted in predictions.items():
                s = e['scores'][name]
                err = target-predicted
                j = s['worst']
                assert abs(abs(err[j])-max(abs(err)))<1e-9
                assert abs(s['actual']-target[j])<1e-10 and abs(s['forecast']-predicted[j])<1e-10
                max_error = max(max_error,abs(np.linalg.norm(err)/np.sqrt(err.size)-s['rmse']))
        all_keys = [*e['ids'],*(k for pair in keys for k in pair)]
        assert Counter(cases[k]['mean']['level'] for k in all_keys)==e['support']
        labels = lambda pair: [cases[k]['first_token_id'] for k in pair]
        assert all(labels(k)==labels(e['ids']) for k in keys)==e['strict_match']
    assert max_error<1e-10
    save(OUT/'validation.json',dict(cases=len(cases),family_means=len(bank),held=len(scores),units=a.shape[1],arms=11,
        independent_slopes=slopes,maximum_rmse_error=float(max_error),shuffles=len(fit['shuffles'])))
    rows = []
    for e in edges:
        keys = sources(e)
        rows.append({k:e[k] for k in ('id','ids','names','stage','frame','is_held','strict_match')}|dict(own=keys[:2],peer=keys[2:]))
    selected = [max(scores.values(),key=lambda e:abs(e['scores']['own']['actual']-e['scores']['own']['forecast'])),
                min(scores.values(),key=lambda e:e['scores']['peer']['rmse']-e['scores']['own']['rmse']),
                next(e for e in scores.values() if e['strict_match']),
                next(e for e in edges if e['stage']=='confirm' and e['frame']==0),edges[0]]
    probes = []
    for e in selected:
        j = e['scores']['own']['worst'] if e['is_held'] else 17
        keys = e['ids']
        vals = [float(a[index[k],j]) for k in keys]
        means = [float(mu[k][j]) for k in keys] if e['stage']=='confirm' else []
        donors = sources(e)
        pred = {name:slopes[name]*float(np.mean([fields(k)[2][j] for k in donors[i:i+2]]))
                for name,i in [('own',0),('peer',2)]} if e['is_held'] else {}
        probes.append(dict(pair=e['id'],case=keys[1],name=e['names'][1],values=vals,means=means,unit=j,pred=pred,
            actual=[e['outputs'],e['references']],token=[cases[k]['input_token'] for k in keys],position=[cases[k]['position'] for k in keys],
            donors=[[float(a[index[k],j]) for k in pair] for pair in donors],scope=e['stage']))
    save(OUT/'view-check.json',dict(pairs=len(rows),probes=probes))
    short = {k:{s:q[s] for s in ('noun','prompt','position','input_ids','e_positions','g_positions','first_token_id','output','expected','grade','mean')} for k,q in cases.items()}
    directory=Path(__file__).parent
    template=(directory/'colour_residual_view.html').read_text('utf8')
    shared=(directory/'epithet_pair_view.html').read_text('utf8')
    css=(directory/'colour_factor_view.html').read_text('utf8').split('<style>',1)[1].split('</style>',1)[0]
    template=template.replace('/*STYLE*/',css).replace('/*EVENTS*/',shared[shared.index('plot.onpointerdown'):shared.index("el('query').value=decodeURIComponent")])
    payload={'ROWS':rows,'QS':short,'NATIVE':{k:pack(native[index[k]].astype('<u2').tobytes()) for k in ids},
             'BANK':{k:pack(v.astype('<f8').tobytes()) for k,v in bank.items()},'SCALE':fit['coefficients']['genuine']}
    for key,data in payload.items():
        template=template.replace('/*'+key+'*/',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (OUT/PAGE).write_text(template,encoding='utf8')
    save(OUT/'lookup.json',[dict(id=k,name=q['noun'],aliases=[],measured=True) for k,q in cases.items()])
    print('Verified 192 held contrasts and 11 arms. Wrote the 1152-question replay.',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        review()
