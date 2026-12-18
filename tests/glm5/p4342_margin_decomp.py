# P4342 — base 边际协变量分解（PREREG v1, 2026-12-16 21:08 冻结）
# P4340 硬伤①闭合：同剂量效能降 vs base 边际抬升的分离。
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4342_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
LAMBDAS = [1, 2, 4, 8]
MIN_N = 10
GAP_EXPLAINS = 0.15
GAP_RESIDUAL = 0.30
ANCHOR_TOL = 0.05
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    rng = np.random.default_rng(11)
    base = rng.standard_normal((50, 4))
    ks = np.zeros(50, dtype=np.int64)
    kd = np.ones(50, dtype=np.int64)
    margin = base[np.arange(50), ks] - base[np.arange(50), kd]
    assert margin.shape == (50,)
    # quartile edges on pooled sample, assignment by searchsorted
    x = rng.standard_normal(200)
    edges = np.quantile(x, [0.25, 0.5, 0.75])
    lab = np.searchsorted(edges, x, side='right')
    assert set(np.unique(lab)) <= {0, 1, 2, 3}
    # LS 3-coef solve sanity
    X = np.column_stack([np.ones(50), margin, rng.standard_normal(50)])
    beta = np.array([1.0, 2.0, -3.0])
    y = X @ beta + rng.standard_normal(50) * 0.01
    hat = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(hat, beta, atol=0.1)
    # flip=0.5 threshold interpolation
    cs = np.array([1.0, 2.0, 4.0, 8.0])
    fl = np.array([0.1, 0.3, 0.7, 0.9])
    c50 = c50_of(cs, fl)
    assert 1.0 < c50 < 8.0
    assert (MIN_N, GAP_EXPLAINS, GAP_RESIDUAL, ANCHOR_TOL) == \
        (10, 0.15, 0.30, 0.05)
    assert LAMBDAS == [1, 2, 4, 8]
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
    log('selftest PASS')


def c50_of(cs, fl):
    """minimal dose multiplier c where interpolated flip >= 0.5."""
    cs = np.asarray(cs, dtype=np.float64)
    fl = np.asarray(fl, dtype=np.float64)
    if fl.max() < 0.5:
        return float('nan')
    if fl.min() >= 0.5:
        return float(cs.min())
    lc = np.log(cs)
    return float(np.exp(np.interp(0.5, fl, lc)))


def ls_fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main(model):
    np.random.seed(4342)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    rep38 = json.load(open(os.path.join(P38_RES, f'report_{model}.json')))
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    rows = []
    ents = P19.new_entities()
    for ksw in P19.CLS_WORDS:
        for kdw in P19.CLS_WORDS:
            if kdw == ksw:
                continue
            for _d, _c, e in ents:
                rows.append((ksw, kdw, e))
    assert len(rows) == 156 and rows[0] == ('水果', '动物', ents[0][2])

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    margins, anchors = {}, {}
    for si in range(5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        base = P19.cls_logits_batch(
            m, z['Hr'].astype(np.float32), tok_ids)
        # margin = base[ks] - max_other
        b = base.copy()
        b[np.arange(156), ks] = -np.inf
        margins[si] = base[np.arange(156), ks] - b.max(axis=1)
        anchors[si] = abs(float(np.median(base[np.arange(156), ks]))
                          - rep38['steps'][str(si)]['base_med'])
        np.savez_compressed(os.path.join(RES, f'base_{model}_step{si}.npz'),
                            base=base.astype(np.float32))
    m.close()
    anchor_ok = all(v < ANCHOR_TOL for v in anchors.values())
    log(f'anchor devs: {anchors} ok={anchor_ok}')
    if not anchor_ok:
        rep = dict(model=model, verdict='ANCHOR_FAIL', prereg_sha=PREREG_SHA,
                   anchor_devs={str(k): round(v, 4)
                                for k, v in anchors.items()})
        json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                            encoding='utf-8'), ensure_ascii=False, indent=1)
        log(f'VERDICT {model} = ANCHOR_FAIL')
        return

    # quartile edges on pooled steps1-4 valid margins (per-step collection)
    late = {c: [] for c in LAMBDAS}
    m_late_parts, lab_parts = [], []
    for si in range(1, 5):
        base = np.load(os.path.join(
            RES, f'base_{model}_step{si}.npz'))['base']
        idx = np.where(np.argmax(base, axis=1) == ks)[0]
        m_late_parts.append(margins[si][idx])
        for c in LAMBDAS:
            late[c].append(raw40[f'{si}:src_dm_c{c}'][idx])
    m_late = np.concatenate(m_late_parts)
    edges = np.quantile(m_late, [0.25, 0.5, 0.75])
    lab_late = np.searchsorted(edges, m_late, side='right')
    fl_late_all = {c: np.concatenate(late[c]) for c in LAMBDAS}

    strata, gaps, sparse = {}, [], []
    base0 = np.load(os.path.join(RES, f'base_{model}_step0.npz'))['base']
    idx0 = np.where(np.argmax(base0, axis=1) == ks)[0]
    lab0 = np.searchsorted(edges, margins[0][idx0], side='right')
    for g in range(4):
        n_late = int((lab_late == g).sum())
        fl_late = {c: (float(np.nanmean(fl_late_all[c][lab_late == g]))
                       if n_late else float('nan')) for c in LAMBDAS}
        n0 = int((lab0 == g).sum())
        fl_0 = {c: (float(np.nanmean(raw40[f'0:src_dm_c{c}'][idx0]
                                     [lab0 == g])) if n0 else float('nan'))
                for c in LAMBDAS}
        ok = n_late >= MIN_N and n0 >= MIN_N
        strata[g] = dict(n0=n0, n_late=n_late, flip_step0=fl_0,
                         flip_late=fl_late, gated=bool(ok),
                         c50_step0=round(c50_of(LAMBDAS,
                                                list(fl_0.values())), 2),
                         c50_late=round(c50_of(LAMBDAS,
                                               list(fl_late.values())), 2))
        if ok:
            gaps.append(abs(fl_0[1] - fl_late[1]))
        else:
            sparse.append(g)
        log(f'stratum {g}: {strata[g]}')
    gap1 = float(np.mean(gaps)) if len(gaps) >= 2 else float('nan')

    # LS: flip01 ~ [1, log_dose, margin, is_late] pooled all steps valid rows
    # (step0 rows is_late=0 give the contrast; c-ladder exists at step0 too)
    Xs, ys = [], []
    for si in range(5):
        base = np.load(os.path.join(RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base, axis=1) == ks
        idx = np.where(valid)[0]
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        dose = float(np.median(np.linalg.norm(
            (z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)),
            axis=1)))
        for c in LAMBDAS:
            fv = raw40[f'{si}:src_dm_c{c}'][idx].astype(np.float64)
            Xs.append(np.column_stack([np.ones(len(idx)),
                                       np.full(len(idx), np.log(dose * c)),
                                       margins[si][idx],
                                       np.full(len(idx), float(si >= 1))]))
            ys.append(fv)
    X = np.concatenate(Xs, 0)
    y = np.concatenate(ys, 0)
    okm = ~np.isnan(y)
    beta = ls_fit(X[okm], y[okm])

    if len(gaps) < 2:
        verdict = 'SPARSE_INCONCLUSIVE'
    elif gap1 < GAP_EXPLAINS:
        verdict = 'MARGIN_EXPLAINS'
    elif gap1 >= GAP_RESIDUAL:
        verdict = 'RESIDUAL_EFFICACY_LOSS'
    else:
        verdict = 'MIXED_MARGIN_PARTIAL'
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(ANCHOR_TOL=ANCHOR_TOL, MIN_N=MIN_N,
                         GAP_EXPLAINS=GAP_EXPLAINS,
                         GAP_RESIDUAL=GAP_RESIDUAL,
                         anchor_ok=bool(anchor_ok),
                         anchor_devs={str(k): round(v, 4)
                                      for k, v in anchors.items()},
                         gap1=round(gap1, 4) if gap1 == gap1 else None,
                         n_gated_strata=len(gaps),
                         sparse_strata=sparse,
                         quartile_edges=[round(float(e), 3)
                                         for e in edges],
                         beta_logdose=round(float(beta[1]), 5),
                         beta_margin=round(float(beta[2]), 5),
                         beta_is_late=round(float(beta[3]), 5)),
               strata={str(k): v for k, v in strata.items()})
    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'), prereg_sha=PREREG_SHA,
        ks=ks, kd=kd, edges=edges,
        **{f'margin_{si}': margins[si].astype(np.float32)
           for si in range(5)})
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} gap1={gap1}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
