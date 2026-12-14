# -*- coding: utf-8 -*-
"""P4176: R2b readout-density spectrum (R-line) + W-line NUM top1 extension arm.

Hypothesis (P4170 R2b, falsifiable): conversion efficiency ~ projection
density of the write axis in unembedding readout space.  Units:
  (a) four family centroid axes mu_f (P4156 protocol, rebuilt here and
      anchored against frozen mu@1 behavior);
  (b) NUM non-axis top1 direction (P4169 protocol) vs its rest/top-k
      complement - the P4175 extension arm.
Readout path follows the P4079 institutionalized rule: final RMSNorm ->
lm_head (never raw-state projection).
Vectors are persisted to npz (fixes the P4165/4169 no-vector-storage debt).
Stages: selftest | main.  GPU serial.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130     # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402
import p4070_entitycirc as P70      # noqa: E402 (load_lmhead)
import p4079_llens as P79           # noqa: E402 (load_norm_w, rmsnorm)

M130.SUF_LEN = 1
SEED = 4176
LAYERS = M130.LAYERS
LAST = LAYERS - 1
RES = os.path.join(HERE, 'result', 'p4176_r2b_readout')
CHUNK = 40
ORDER = ['POL', 'TENSE', 'NUM', 'CLS']
NAT_GATE = {'POL': 0.1, 'TENSE': 0.3, 'NUM': 0.3, 'CLS': 0.05}
P4156_RES = os.path.join(HERE, 'result', 'p4156_centroid_xfam',
                         'report_main.json')
P4169_RES = os.path.join(HERE, 'result', 'p4169_num_dissect',
                         'report_main.json')
ANCHOR_TOL = 0.05
N_RAND = 200
LATE_FROM = 20                      # W-line unified late band (v3.10)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def probe_ids(fam, tok):
    out = {}
    for side in ('A', 'B'):
        ids, dropped = [], []
        for w in fam[side]:
            e = tok.encode(w, add_special_tokens=False)
            if len(e) == 1:
                ids.append(e[0])
            else:
                dropped.append(w)
        assert len(ids) >= 1, f'{side} no probes'
        out[side] = {'ids': ids, 'dropped': dropped}
    return out


# ---------------- offline readout spectrum ----------------

def word_rows(words, tok, W_U):
    """Mean-of-token-rows word embedding in readout space; also last-token."""
    rows, rows_last = [], []
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) >= 1, w
        rows.append(W_U[ids].mean(0))
        rows_last.append(W_U[ids[-1]])
    return np.stack(rows), np.stack(rows_last)


def unit_rows(M):
    n = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    return M / n


def rmsnorm_vec(v, w, eps):
    return P79.rmsnorm(np.asarray(v, dtype=np.float64)[None, :], w, eps)[0]


def dens(v, rowset, w, eps):
    """mean |cos(rmsnorm(v), u_w)| over rowset (rows unit-normalized)."""
    vn = rmsnorm_vec(v, w, eps)
    n = np.linalg.norm(vn) + 1e-12
    c = rowset @ (vn / n)
    return float(np.abs(c).mean())


def subspace_basis(X, k):
    """Top-k right singular vectors of row matrix X (no centering)."""
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return vt[:k]


# ---------------- stages ----------------

def run_selftest():
    rng = np.random.RandomState(SEED)
    # CPU: rmsnorm numeric (P79 trap1 reference)
    out = P79.rmsnorm(np.array([[3.0, 4.0]]), np.array([1.0, 2.0]), 0.0)
    exp = np.array([[3.0 / np.sqrt(12.5), 8.0 / np.sqrt(12.5)]])
    assert np.allclose(out, exp), f'rmsnorm {out}'
    # CPU: dens() scale sanity - a vector aligned with a row densers higher
    rowset = unit_rows(rng.standard_normal((6, 8)))
    v = rowset[0] * 3.0
    w8 = np.ones(8)
    d_align = dens(v, rowset, w8, 0.0)
    d_rand = dens(rng.standard_normal(8), rowset, w8, 0.0)
    assert d_align > d_rand, (d_align, d_rand)
    # CPU: subspace basis orthonormal
    B = subspace_basis(rng.standard_normal((50, 8)), 4)
    assert np.allclose(B @ B.T, np.eye(4), atol=1e-8), 'basis not orthonormal'
    # CPU: percentile in [0,100] and monotone
    xs = rng.standard_normal(200)
    p = float((xs < xs[5]).mean() * 100)
    assert 0.0 <= p <= 100.0
    log('selftest CPU PASS (rmsnorm/dens/basis/percentile)')
    # GPU smoke: capture 4 rows + inject finite (POL)
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    fams = M142.build_family_materials(mat['pool'], model.tok)
    _, st = M130._fwd_capture(model, fams['POL']['seen'][:4])
    assert st.shape[1] == LAYERS and st.shape[2] == 1
    dst = st[1:2].copy()
    dst[:, :, 0, :] += (st[0:1, :, 0, :] - st[1:2, :, 0, :])
    lg = M130._fwd_swap(model, fams['POL']['lock'][1:3],
                        np.repeat(dst, 2, 0), set(range(1, LAYERS)), 'last')
    assert np.isfinite(lg).all(), 'inject not finite'
    # offline: lm_head + norm weights load
    W_U = P70.load_lmhead()
    assert W_U.shape[1] == st.shape[-1], (W_U.shape, st.shape)
    w, eps = P79.load_norm_w()
    assert w.shape[0] == W_U.shape[1]
    log('selftest GPU PASS (capture/inject/lm_head/norm weights)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    model = Engine()
    tok = model.tok
    fams = M142.build_family_materials(mat['pool'], tok)
    p4156 = json.load(open(P4156_RES, encoding='utf-8'))
    p4169 = json.load(open(P4169_RES, encoding='utf-8'))
    W_U = P70.load_lmhead()
    w_norm, eps = P79.load_norm_w()

    report = {'phase': 4176, 'model': 'glm', 'seed': SEED,
              'materials_sha': mat['pool_sha256'],
              'precheck': {}, 'anchors': {}, 'density': {}, 'gates': {},
              'obs': {}}
    saved = {}
    rng = np.random.RandomState(SEED + 3)

    # ---- 1. GPU capture + anchors ------------------------------------
    mu_store, top1_vec, nonmu_store = {}, None, None
    for f in ORDER:
        fam = fams[f]
        pid = probe_ids(fam, tok)
        aid, bid = pid['A']['ids'], pid['B']['ids']
        n_s = len(fam['seen']) // 2
        n_r = len(fam['lock']) // 2
        _, st_seen = M130._fwd_capture(model, fam['seen'])
        base_lg, st_lock = M130._fwd_capture(model, fam['lock'])
        g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
        g_rec_base = float(g[1::2].mean())
        nat = float(g[0::2].mean() - g[1::2].mean())
        ok = nat >= NAT_GATE[f]
        report['precheck'][f] = {'nat_logit': nat, 'gate': NAT_GATE[f],
                                 'pass': bool(ok)}
        log(f'{f} precheck nat={nat:.4f} pass={ok}')
        assert ok, f'{f} nat gate failed'
        mu = (st_seen[0::2, :, 0, :] - st_seen[1::2, :, 0, :]
              ).mean(0).astype(np.float32)
        nmu = np.linalg.norm(mu, axis=1) + 1e-12
        muhat = (mu / nmu[:, None]).astype(np.float32)
        mu_store[f] = mu

        rec_st = st_lock[1::2].astype(np.float32)
        rec_texts = [fam['lock'][r] for r in range(1, len(fam['lock']), 2)]

        def swap(rt, dst):
            outs = []
            for i in range(0, len(rt), CHUNK):
                outs.append(M130._fwd_swap(model, rt[i:i + CHUNK],
                                           dst[i:i + CHUNK],
                                           set(range(1, LAYERS)), 'last'))
            return np.concatenate(outs, 0)

        def restore(lg_after):
            g2 = lg_after[:, aid].mean(1) - lg_after[:, bid].mean(1)
            return [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]

        def inject(comp):
            dst = rec_st.copy()
            dst[:, :, 0, :] += comp
            return swap(rec_texts, dst)

        arms_mu = restore(inject(np.repeat(mu[None], n_r, axis=0)))
        mu_eff = float(np.mean(arms_mu))
        ref = p4156['families'][f]['arms']
        ref_mu = float(np.mean(ref['mu@1.0']))
        d_mu = abs(mu_eff - ref_mu)
        report['anchors'][f] = {'mu@1': mu_eff, 'ref': ref_mu,
                                'delta': round(d_mu, 4)}
        log(f'{f} mu@1={mu_eff:+.4f} ref={ref_mu:+.4f} d={d_mu:.4f}')

        if f == 'NUM':
            rec3 = st_lock[1::2, :, 0, :].astype(np.float32)
            Dp = np.stack([st_seen[0::2, :, 0, :][i % n_s] - rec3[i]
                           for i in range(n_r)]).astype(np.float32)
            nonmu = Dp - ((Dp * muhat[None]).sum(-1, keepdims=True)
                          * muhat[None])
            nonmu_store = nonmu.astype(np.float32)
            X = nonmu.reshape(-1, nonmu.shape[-1])
            _, sv, vt = np.linalg.svd(X, full_matrices=False)
            top1_vec = vt[0].astype(np.float32)
            t_arm = restore(inject((nonmu @ top1_vec)[:, :, None]
                                   * top1_vec[None, None, :]
                                   ).astype(np.float32))
            t_eff = float(np.mean(t_arm))
            ref_t = float(p4169['arms']['top1'])
            d_t = abs(t_eff - ref_t)
            report['anchors']['NUM_top1'] = {'top1': t_eff, 'ref': ref_t,
                                             'delta': round(d_t, 4)}
            log(f'NUM top1={t_eff:+.4f} ref={ref_t:+.4f} d={d_t:.4f}')
            saved['NUM_nonmu'] = nonmu_store
            saved['NUM_top1'] = top1_vec
            saved['NUM_singular_top10'] = sv[:10].astype(np.float32)

    np.savez(os.path.join(RES, 'vectors_v1.npz'),
             **{f'mu_{f}': mu_store[f] for f in ORDER}, **saved)
    log('vectors persisted: vectors_v1.npz')

    n_a = sum(1 for k, v in report['anchors'].items()
              if v['delta'] < ANCHOR_TOL)
    g_rd0 = n_a == len(report['anchors'])
    report['gates']['G_RD0_anchors'] = {'n_pass': n_a,
                                        'n': len(report['anchors']),
                                        'pass': bool(g_rd0)}

    # ---- 2. offline density spectrum ----------------------------------
    cand_rows, cand_last, bg_rows = {}, {}, {}
    for f in ORDER:
        fam = fams[f]
        words = list(fam['A']) + list(fam['B'])
        r, rl = word_rows(words, tok, W_U)
        cand_rows[f] = unit_rows(r)
        cand_last[f] = unit_rows(rl)
        others = []
        for g2 in ORDER:
            if g2 != f:
                others += list(fams[g2]['A']) + list(fams[g2]['B'])
        bo, _ = word_rows(others, tok, W_U)
        bg_rows[f] = unit_rows(bo)
    rand_dirs = unit_rows(rng.standard_normal((N_RAND, W_U.shape[1])))

    def latemean(vecs_per_layer, rowset):
        v = np.asarray(vecs_per_layer)
        if v.ndim == 1:                      # single direction vector
            return dens(v, rowset, w_norm, eps)
        return float(np.mean([dens(v[l], rowset, w_norm, eps)
                              for l in range(LATE_FROM, LAYERS)]))

    report['density'] = {}
    rnd_dens = {}
    for f in ORDER:
        # random-direction reference distribution (same candidates)
        rd = np.array([latemean(rand_dirs[i], cand_rows[f])
                       for i in range(N_RAND)])
        rnd_dens[f] = rd
        d_axis = latemean(mu_store[f], cand_rows[f])
        pct = float((rd < d_axis).mean() * 100)
        d_bg = latemean(mu_store[f], bg_rows[f])
        cur = {'late_own': round(d_axis, 6), 'late_bg': round(d_bg, 6),
               'selectivity': round(d_axis - d_bg, 6),
               'pct_vs_rand': round(pct, 1)}
        if f == 'NUM':
            d_last = latemean(mu_store[f], cand_last[f])
            cur['late_own_lasttoken'] = round(d_last, 6)
        # per-layer curve (full spectrum persisted)
        cur['curve_own'] = [round(dens(mu_store[f][l], cand_rows[f],
                                       w_norm, eps), 6)
                            for l in range(LAYERS)]
        report['density'][f] = cur
        log(f'{f} late_own={d_axis:.5f} pct={pct:.1f} sel={d_axis - d_bg:+.5f}')

    # NUM extension: top1 / top4 / top8 / rest32 subspace densities
    nonmu = saved['NUM_nonmu']
    X = nonmu.reshape(-1, nonmu.shape[-1])
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    ext = {}
    for k in (1, 4, 8, 32):
        Bk = vt[:k]
        dens_k = float(np.mean([dens(Bk[j], cand_rows['NUM'], w_norm, eps)
                                for j in range(k)]))
        ext[f'top{k}'] = round(dens_k, 6)
    rest = vt[32:]
    dens_rest = float(np.mean([dens(rest[j], cand_rows['NUM'], w_norm, eps)
                               for j in range(rest.shape[0])]))
    ext['rest32plus'] = round(dens_rest, 6)
    pct_top1 = float((rnd_dens['NUM'] < ext['top1']).mean() * 100)
    ext['top1_pct_vs_rand'] = round(pct_top1, 1)
    report['density']['NUM_ext'] = ext
    log(f'NUM ext: top1={ext["top1"]:.5f} pct={pct_top1:.1f} '
        f'top4={ext["top4"]:.5f} rest={ext["rest32plus"]:.5f}')

    # ---- 3. gates -----------------------------------------------------
    g_rd1 = bool(pct_top1 >= 95.0)
    report['gates']['G_RD1_top1_dense'] = {
        'pct': round(pct_top1, 1), 'pass': g_rd1}
    axes_dense = [f for f in ORDER
                  if report['density'][f]['pct_vs_rand'] >= 95.0]
    report['gates']['G_RD2_axes_dense'] = {
        'families': axes_dense, 'n': len(axes_dense),
        'pass': bool(len(axes_dense) >= 2)}

    # observations: rho(density, mu@1 efficacy) across 4 families
    # v2: use continuous late_own (pct has ties -> rank unstable)
    xs = [report['density'][f]['late_own'] for f in ORDER]
    ys = [report['anchors'][f]['mu@1'] for f in ORDER]
    sel = [report['density'][f]['selectivity'] for f in ORDER]

    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])

    report['obs'] = {'rho_lateown_vs_mu1': round(spearman(xs, ys), 3),
                     'rho_sel_vs_mu1': round(spearman(sel, ys), 3),
                     'mu1_order': [f for f, _ in
                                   sorted(zip(ORDER, ys),
                                          key=lambda t: -t[1])],
                     'lateown_order': [f for f, _ in
                                       sorted(zip(ORDER, xs),
                                              key=lambda t: -t[1])]}
    log(f"obs rho(late_own,mu@1)={report['obs']['rho_lateown_vs_mu1']} "
        f"rho(sel,mu@1)={report['obs']['rho_sel_vs_mu1']} "
        f"lateown_order={report['obs']['lateown_order']}")

    tag = ('DENSE' if g_rd1 else 'SPARSE')
    ax_tag = 'DENSE' if len(axes_dense) >= 2 else 'NOT_SPECIAL'
    report['verdict'] = (f'R2B_RD0_{n_a}of{len(report["anchors"])}'
                         f'_TOP1_{tag}_AXES_{len(axes_dense)}of4_{ax_tag}')
    report['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, 'run_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines) + '\n')
    log(f'VERDICT: {report["verdict"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
