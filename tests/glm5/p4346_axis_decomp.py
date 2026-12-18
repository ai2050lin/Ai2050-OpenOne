# P4346 — 注入轴间构成分解（PREREG v1, 2026-12-16 21:20 冻结）
# 零 GPU 主检验（逐轴占比协变量）+ GPU 单轴 restricted 臂定位。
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

RES = os.path.join(HERE, 'result', 'p4346_axis_decomp')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4346_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
LAMBDAS = [1, 4]
AXES = [0, 1, 2]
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
    rng = np.random.default_rng(23)
    D = rng.standard_normal((6, 16))
    U = np.linalg.svd(rng.standard_normal((3, 16)), full_matrices=False)[2]
    d0 = np.linalg.norm(D @ U.T, axis=1) * 2.0
    lam = d0 / np.maximum(np.linalg.norm(D @ U.T, axis=1), 1e-8)
    v = lam[:, None] * (D @ U.T)
    assert np.allclose(np.linalg.norm(v, axis=1), d0, atol=1e-9)
    share = np.abs(v) / d0[:, None]
    assert np.allclose((share ** 2).sum(1), 1.0, atol=1e-9)
    # single-axis restricted arm: axis-restricted norm = |v_ij|
    Hp = D + (v[:, [0]] * U[[0]])
    assert np.allclose((Hp - D), np.outer(v[:, 0], U[0]))
    assert spearman([1, 2, 3], [1, 2, 3]) == 1.0
    assert (REPRO_TOL, RHO_CONF, RHO_ABSENT) == (0.01, 0.30, 0.10)
    assert LAMBDAS == [1, 4] and AXES == [0, 1, 2]
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
    log('selftest PASS')


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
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

    # repro anchor (aggregates)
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

    # v_i per step (matched c=1), shares, margins, valid
    v_all, lam_all, share_all, m_all, v_all_m = {}, {}, {}, {}, {}
    for si in range(5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        proj = D @ U_src.T
        ds = np.linalg.norm(proj, axis=1)
        d0 = np.linalg.norm((np.load(os.path.join(
            P38_RES, f'states_{model}_step0.npz'))
            ['Hd'].astype(np.float64)
            - np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
            ['Hr'].astype(np.float64)) @ U_src.T, axis=1)
        lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        v_all[si] = lam[:, None] * proj
        lam_all[si] = lam
        share_all[si] = np.abs(v_all[si]) / np.maximum(
            np.linalg.norm(v_all[si], axis=1, keepdims=True), 1e-8)
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(np.float64)
        v_all_m[si] = np.argmax(base, axis=1) == ks
        b = base.copy()
        b[np.arange(156), ks] = -np.inf
        m_all[si] = base[np.arange(156), ks] - b.max(axis=1)
    lab_all = {si: np.searchsorted(edges, m_all[si], side='right')
               for si in range(5)}

    # GPU: single-axis restricted arms
    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    axis_flips, raw_store = {}, {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        for j in AXES:
            for c in LAMBDAS:
                Hp = Hr + ((c * lam_all[si] * v_all[si][:, j]))[:, None] \
                    * U_src[[j]]
                lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
                fv = np.where(v_all_m[si],
                              np.argmax(lg, axis=1) == kd, np.nan)
                key = f'{si}:ax{j}_c{c}'
                axis_flips[key] = round(float(np.nanmean(fv)), 4)
                raw_store[key] = fv.astype(np.float32)
        log(f'step {si}: ' + ' '.join(
            f'ax{j}:c{c}={axis_flips[f"{si}:ax{j}_c{c}"]:.3f}'
            for j in AXES for c in LAMBDAS))
    m.close()

    # zero-GPU covariate: margin-stratified rho(flip@matched c=1, share_ij)
    rho_by_stratum = {g: {} for g in range(4)}
    stratum_n = {}
    for g in range(4):
        for j in AXES:
            xs, ys = [], []
            for si in range(1, 5):
                msk = v_all_m[si] & (lab_all[si] == g)
                xs.append(share_all[si][msk, j])
                ys.append(raw40[f'{si}:src_dm_c1'][msk])
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            ok = ~np.isnan(y)
            stratum_n[g] = int(ok.sum())
            rho_by_stratum[g][j] = round(spearman(x[ok], y[ok]), 3) \
                if ok.sum() >= 10 else None
    gated = [g for g in range(4)
             if all(rho_by_stratum[g][j] is not None for j in AXES)]
    if len(gated) < 2:
        verdict = 'SPARSE_INCONCLUSIVE'
    else:
        rho_axis = {j: round(float(np.mean([rho_by_stratum[g][j]
                                            for g in gated])), 3)
                    for j in AXES}
        rho_axis_abs = max(abs(v) for v in rho_axis.values())
        if rho_axis_abs >= RHO_CONF:
            verdict = 'AXIS_LOCUS_CONFIRMED'
        elif rho_axis_abs < RHO_ABSENT:
            verdict = 'AXIS_LOCUS_ABSENT'
        else:
            verdict = 'PARTIAL_AXIS_LOCUS'
    # consistency: which axis flips alone (c=1) vs |rho| ranking
    ax_flip_c1 = {j: round(float(np.mean(
        [axis_flips[f'{si}:ax{j}_c1'] for si in range(1, 5)])), 4)
        for j in AXES}
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(REPRO_TOL=REPRO_TOL, RHO_CONF=RHO_CONF,
                         RHO_ABSENT=RHO_ABSENT, repro_ok=bool(repro_ok),
                         repro_max_dev=round(max(repro.values()), 5),
                         rho_axis=rho_axis,
                         rho_axis_abs=round(rho_axis_abs, 3),
                         rho_by_stratum={str(g): rho_by_stratum[g]
                                         for g in range(4)},
                         stratum_n=stratum_n,
                         gated_strata=gated,
                         axis_flip_c1=ax_flip_c1,
                         axis_flip_c4={j: round(float(np.mean(
                             [axis_flips[f'{si}:ax{j}_c4']
                              for si in range(1, 5)])), 4) for j in AXES}))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd, **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} rho_axis={rho_axis} '
        f'ax_flip_c1={ax_flip_c1}')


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
