# P4344 — 残差 gap 几何定位（PREREG v1, 2026-12-16 21:14 冻结）
# P4342 第三因子（部分几何偏移）的行级几何定位：零 GPU 纯分析。
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402
import p4322_f3_subspace as P22  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4344_geo_locus')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P22_RES = P22.RES
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4344_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
REPRO_TOL = 0.01
RHO_CONF = 0.30
RHO_ABSENT = 0.10
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float('nan')


def selftest():
    rng = np.random.default_rng(19)
    # projection share identity
    D = rng.standard_normal((10, 16))
    U = np.linalg.svd(rng.standard_normal((3, 16)), full_matrices=False)[2]
    s = np.linalg.norm(D @ U.T, axis=1) / np.linalg.norm(D, axis=1)
    assert s.shape == (10,) and np.all(s >= 0) and np.all(s <= 1 + 1e-10)
    # cross-Gram singular values in [0,1] and formula trap check
    U1 = np.linalg.svd(rng.standard_normal((5, 16)), full_matrices=False)[2][:3]
    U2 = np.linalg.svd(rng.standard_normal((5, 16)), full_matrices=False)[2][:3]
    sv = np.linalg.svd(U1 @ U2.T, compute_uv=False)
    assert sv.shape == (3,) and np.all(sv <= 1 + 1e-10)
    bad = np.linalg.svd(U1.T @ U2, compute_uv=False)
    assert bad.size == 16 and bad[0] > 0.99  # trap: wrong formula has s=1
    assert spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert (REPRO_TOL, RHO_CONF, RHO_ABSENT) == (0.01, 0.30, 0.10)
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        assert os.path.exists(os.path.join(P42_RES, f'report_{mdl}.json'))
        assert os.path.exists(os.path.join(P22_RES, f'raw_{mdl}.npz'))
    log('selftest PASS')


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    rep40 = json.load(open(os.path.join(P40_RES, f'report_{model}.json')))
    rep42 = json.load(open(os.path.join(P42_RES, f'report_{model}.json')))
    edges = np.array(rep42['gate']['quartile_edges'])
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

    # repro anchor: recompute steps1-4 pooled means from raw40 and compare
    # with P4340 frozen gate aggregates (c1/c8)
    repro = {}
    for c, key in ((1, 'c1'), (8, 'c8')):
        means = []
        for si in range(1, 5):
            base = np.load(os.path.join(
                P42_RES, f'base_{model}_step{si}.npz'))['base']
            valid = np.argmax(base.astype(np.float64), axis=1) == ks
            fv = raw40[f'{si}:src_dm_c{c}'][valid]
            means.append(float(np.nanmean(fv)))
        repro[key] = round(abs(float(np.mean(means))
                               - rep40['gate'][key]), 5)
    repro_ok = max(repro.values()) < REPRO_TOL
    log(f'repro max dev={max(repro.values())} ok={repro_ok}')
    if not repro_ok:
        json.dump(dict(model=model, verdict='ANCHOR_FAIL',
                       prereg_sha=PREREG_SHA, repro=repro),
                  open(os.path.join(RES, f'report_{model}.json'), 'w',
                       encoding='utf-8'), ensure_ascii=False, indent=1)
        log(f'VERDICT {model} = ANCHOR_FAIL')
        return

    # per-row projection shares + valid + margins
    s_all, t_all, m_all, v_all, flip1_all = {}, {}, {}, {}, {}
    for si in range(5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        nrm = np.linalg.norm(D, axis=1)
        s_all[si] = np.linalg.norm(D @ U_src.T, axis=1) / nrm
        t_all[si] = np.linalg.norm(D @ U_f3.T, axis=1) / nrm
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(np.float64)
        v_all[si] = np.argmax(base, axis=1) == ks
        b = base.copy()
        b[np.arange(156), ks] = -np.inf
        m_all[si] = base[np.arange(156), ks] - b.max(axis=1)
        flip1_all[si] = raw40[f'{si}:src_dm_c1']
        np.savez_compressed(
            os.path.join(RES, f'geo_{model}_step{si}.npz'),
            s=s_all[si].astype(np.float32), t=t_all[si].astype(np.float32))

    # subspace-level alignment (cross-Gram)
    U0 = np.linalg.svd(
        (np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
         ['Hd'].astype(np.float64)
         - np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
         ['Hr'].astype(np.float64)), full_matrices=False)[2][:3]
    Dl = np.concatenate([
        np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        ['Hd'].astype(np.float64)
        - np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        ['Hr'].astype(np.float64) for si in range(1, 5)], 0)
    Ul = np.linalg.svd(Dl, full_matrices=False)[2][:3]
    cos0 = np.linalg.svd(U0 @ U_src.T, compute_uv=False)
    cosl = np.linalg.svd(Ul @ U_src.T, compute_uv=False)
    log(f'cross-Gram sv step0={np.round(cos0, 3)} late={np.round(cosl, 3)}')

    # row-level locus: margin-stratified spearman(flip@matched, s)
    rho_by_stratum, ns = {}, {}
    lab_all = {}
    for si in range(5):
        lab_all[si] = np.searchsorted(edges, m_all[si], side='right')
    for g in range(4):
        xs, ys = [], []
        for si in range(1, 5):
            msk = v_all[si] & (lab_all[si] == g)
            xs.append(s_all[si][msk])
            ys.append(flip1_all[si][msk])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        ok = ~np.isnan(y)
        ns[g] = int(ok.sum())
        rho_by_stratum[g] = round(spearman(x[ok], y[ok]), 3) \
            if ns[g] >= 10 else None
    # pooled (margin-free) for reference
    xq = np.concatenate([s_all[si][v_all[si]] for si in range(1, 5)])
    yq = np.concatenate([flip1_all[si][v_all[si]] for si in range(1, 5)])
    okq = ~np.isnan(yq)
    rho_pooled = round(spearman(xq[okq], yq[okq]), 3)
    # step0 reference
    x0 = s_all[0][v_all[0]]
    y0 = flip1_all[0][v_all[0]]
    ok0 = ~np.isnan(y0)
    rho_step0 = round(spearman(x0[ok0], y0[ok0]), 3)
    # F3 share reference (late)
    xt = np.concatenate([t_all[si][v_all[si]] for si in range(1, 5)])
    rho_t = round(spearman(xt[okq], yq[okq]), 3)

    gated = [v for v in rho_by_stratum.values() if v is not None]
    if len(gated) < 2:
        verdict = 'SPARSE_INCONCLUSIVE'
    else:
        rho_late = float(np.mean(gated))
        if rho_late >= RHO_CONF:
            verdict = 'GEOMETRY_LOCUS_CONFIRMED'
        elif rho_late < RHO_ABSENT:
            verdict = 'GEOMETRY_LOCUS_ABSENT'
        else:
            verdict = 'PARTIAL_LOCUS'
    # s distribution overlap step0 vs late (rank overlap)
    ov = float(np.mean([(xq >= x0.min()).mean(), (x0 <= xq.max()).mean()]))
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(REPRO_TOL=REPRO_TOL, RHO_CONF=RHO_CONF,
                         RHO_ABSENT=RHO_ABSENT, repro_ok=bool(repro_ok),
                         repro_max_dev=round(max(repro.values()), 5),
                         rho_by_stratum=rho_by_stratum,
                         stratum_n=ns, rho_pooled=rho_pooled,
                         rho_step0=rho_step0, rho_t_f3=rho_t,
                         overlap_s=round(ov, 3),
                         crossgram_sv_step0=[round(float(v), 3)
                                             for v in cos0],
                         crossgram_sv_late=[round(float(v), 3)
                                            for v in cosl]))
    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'), prereg_sha=PREREG_SHA,
        ks=ks, kd=kd,
        **{f's_{si}': s_all[si].astype(np.float32) for si in range(5)},
        **{f't_{si}': t_all[si].astype(np.float32) for si in range(5)})
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} rho_strata={rho_by_stratum} '
        f'pooled={rho_pooled} step0={rho_step0}')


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
