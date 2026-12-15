#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4190 L2_REOPEN_EVAL — zero-GPU reconciliation of P4142 G-L4 nonspecific
carrying vs P4188/P4189 axis-specific endpoint carrying.

Arms (all frozen data):
  Q1  equivalence of qwen rec_wrong vs rec_rand (P4142 report arithmetic)
  Q2  axis fraction of G-L4-style wrong/random last-col deltas (glm P4189 fields)
  Q3  magnitude ratio wrong-delta vs own pair-delta
  Q4  descriptive geometry
Verdict per tests/glm5/result/p4190_l2_reopen_eval/PREREG_v1.md (frozen).
"""
import json
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))          # repo root
RES = 'tests/glm5/result'
OUT = os.path.join(RES, 'p4190_l2_reopen_eval')
os.makedirs(OUT, exist_ok=True)
FAMS = ['POL', 'TENSE', 'NUM', 'CLS']
RNG = np.random.default_rng(4190)
LOGF = os.path.join(OUT, 'run_log.txt')


def log(msg):
    line = f'[{msg}]'
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def unit(x):
    return x / (np.linalg.norm(x) + 1e-12)


def frob(a):
    return float(np.linalg.norm(a.reshape(-1)))


def load_states(f, smoke=False):
    tag = 'smoke' if smoke else 'main'
    z = np.load(os.path.join(RES, f'p4189_carry_main/states_{f}_{tag}.npz'))
    return (z['seen_lastcol'].astype(np.float64),
            z['lock_lastcol'].astype(np.float64))


# ---------------------------------------------------------------- selftest
def selftest():
    r = {}
    # s1 projection operator: par extracts exact component, orthogonal residual
    rng = np.random.default_rng(1)
    mu = unit(rng.standard_normal(16))
    X = rng.standard_normal((5, 16))
    par = (X @ mu)[:, None] * mu[None]
    res = X - par
    assert np.allclose(par @ mu, X @ mu, atol=1e-10)
    assert np.allclose(res @ mu, 0, atol=1e-10)
    r['s1_proj'] = 'ok'
    # s2 frobenius ratio sanity: scale-invariance
    a = rng.standard_normal((3, 4, 8))
    assert abs(frob(2 * a) / frob(a) - 2) < 1e-9
    r['s2_frob'] = 'ok'
    # s3 Q1 equivalence formula
    eq = abs(0.557 - 0.478) / max(0.557, 0.478)
    assert abs(eq - 0.142) < 0.01
    r['s3_eq'] = 'ok'
    log(f'selftest {r}')
    return r


# ------------------------------------------------------------------- main
def main():
    rep42 = json.load(open(os.path.join(RES, 'p4142_lockbox2/report_main.json'),
                           encoding='utf-8'))
    report = {'q1': {}, 'q2': {}, 'q3': {}, 'q4': {}, 'anchors': {}}

    # ---- Q1 equivalence (qwen frozen arithmetic) ----
    eqs = {}
    for f in FAMS:
        fr = rep42['families'][f]
        rw, rr = fr['rec_wrong'], fr['rec_rand']
        eqs[f] = abs(rw - rr) / max(abs(rw), abs(rr))
    g_q1 = bool(max(eqs.values()) <= 0.15)
    report['q1'] = {'eq': {k: round(v, 4) for k, v in eqs.items()},
                    'pass': g_q1}
    log(f'Q1 equivalence eq={report["q1"]["eq"]} pass={g_q1}')

    # ---- per-family glm geometry (Q2/Q3/Q4) ----
    muhats, r_ax_w, r_ax_r, rmag, q4 = {}, {}, {}, {}, {}
    n_pairs_ok = True
    expect_npairs = {'POL': 37, 'TENSE': 37, 'NUM': 37, 'CLS': 8}
    # note: P4189 captured CLS 8 pairs; P4142 had seen 10 / lock 8 pairs —
    # geometric quantities use P4189's own capture, registered honestly.
    own_cache = {}
    for f in FAMS:
        st_seen, st_lock = load_states(f)
        n_s = st_seen.shape[0] // 2
        n_r = st_lock.shape[0] // 2
        if n_s != expect_npairs[f] or n_r != expect_npairs[f]:
            n_pairs_ok = False
            log(f'{f} PAIR MISMATCH n_s={n_s} n_r={n_r}')
        # muhat (P4189 convention)
        mu_delta = (st_seen[0::2] - st_seen[1::2]).mean(0)      # (L,W)
        muhat = mu_delta / (np.linalg.norm(mu_delta, axis=1,
                                           keepdims=True) + 1e-12)
        muhats[f] = muhat
        # own pair delta (seen donor - lock recipient), P4189 Dp convention
        Dp_own = np.stack([st_seen[2 * (i % n_s)] - st_lock[2 * i + 1]
                           for i in range(n_r)])
        par_own = (Dp_own * muhat[None]).sum(-1, keepdims=True) * muhat[None]
        own_cache[f] = (Dp_own, par_own, n_s, n_r)
        log(f'{f}: rows seen={st_seen.shape[0]} lock={st_lock.shape[0]} '
            f'||Dp||={frob(Dp_own):.0f}')

    # A0 anchor: cross-family muhat alignment
    mx = 0.0
    for i, a in enumerate(FAMS):
        for b in FAMS[i + 1:]:
            c = np.abs((muhats[a] * muhats[b]).sum(-1)
                       / (np.linalg.norm(muhats[a], axis=1)
                          * np.linalg.norm(muhats[b], axis=1) + 1e-12))
            mx = max(mx, float(c.max()))
    a0 = bool(mx <= 0.30)
    report['anchors'] = {'mu_cross_maxcos': round(mx, 5), 'pass': a0,
                         'pairs_ok': n_pairs_ok}
    log(f'A0 anchor mu cross max|cos|={mx:.4f} pass={a0} '
        f'pairs_ok={n_pairs_ok}')

    for fi, f in enumerate(FAMS):
        g = FAMS[(fi + 1) % 4]
        Dp_own, par_own, n_s_f, n_r = own_cache[f]
        st_seen_g, _ = load_states(g)
        _, st_lock_f = load_states(f)
        n_dw = st_seen_g.shape[0] // 2
        # wrong-arm last-col delta (P4142 construction, lastcol approx)
        Dw = np.stack([st_seen_g[2 * (i % n_dw)] - st_lock_f[2 * i + 1]
                       for i in range(n_r)])
        par_w = (Dw * muhats[f][None]).sum(-1, keepdims=True) * muhats[f][None]
        # random arm: gaussian norm-matched to own donor abs (lastcol Frobenius)
        donor_abs = st_seen_g.copy()          # placeholder, replaced below
        zs = np.load(os.path.join(RES, f'p4189_carry_main/states_{f}_main.npz'))
        seen_f = zs['seen_lastcol'].astype(np.float64)
        donor_abs = np.stack([seen_f[2 * (i % n_s_f)] for i in range(n_r)])
        scale = np.linalg.norm(donor_abs.reshape(n_r, -1), axis=1)
        rnd = RNG.standard_normal(Dw.shape)
        rnd = rnd.reshape(n_r, -1)
        rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
        rnd *= scale[:, None]
        rnd = rnd.reshape(Dw.shape)
        Dr = rnd - st_lock_f[np.arange(1, 2 * n_r, 2)]
        par_r = (Dr * muhats[f][None]).sum(-1, keepdims=True) * muhats[f][None]

        r_ax_w[f] = frob(par_w) / max(frob(par_own), 1e-12)
        r_ax_r[f] = frob(par_r) / max(frob(par_own), 1e-12)
        rmag[f] = frob(Dw) / max(frob(Dp_own), 1e-12)
        # Q4 descriptive
        cos_wr = float((Dw * Dr).sum() / (frob(Dw) * frob(Dr) + 1e-12))
        # -rec alignment: cos(Dw, -rec_states)
        rec = st_lock_f[np.arange(1, 2 * n_r, 2)]
        cos_negrec = float((Dw * (-rec)).sum()
                           / (frob(Dw) * frob(-rec) + 1e-12))
        q4[f] = {'cos_wrong_rand': round(cos_wr, 4),
                 'cos_wrong_negrec': round(cos_negrec, 4)}
        # Q4b signed-coherence diagnostic (descriptive, no gate):
        # Frobenius axis fraction ignores cross-layer sign; coherent axis
        # drive = signed sum of <delta(l), muhat(l)> over layers.
        def scoh(D):
            s = (D * muhats[f][None]).sum(-1)        # (n_r, L) signed
            return {'full': float(np.abs(s.mean(0)).sum()),
                    'late21': float(np.abs(s.mean(0)[21:]).sum()),
                    'last': float(abs(s.mean(0)[-1]))}
        so, sw, sr = scoh(Dp_own), scoh(Dw), scoh(Dr)
        q4[f]['signed_ratio_w'] = {k: round(sw[k] / max(so[k], 1e-12), 3)
                                   for k in so}
        q4[f]['signed_ratio_r'] = {k: round(sr[k] / max(so[k], 1e-12), 3)
                                   for k in so}
        log(f'{f}: r_axis_w={r_ax_w[f]:.4f} r_axis_r={r_ax_r[f]:.4f} '
            f'R_mag={rmag[f]:.1f} cos(w,r)={cos_wr:.4f} '
            f'cos(w,-rec)={cos_negrec:.4f}')

    med_w = float(np.median(list(r_ax_w.values())))
    med_r = float(np.median(list(r_ax_r.values())))
    med_mag = float(np.median(list(rmag.values())))
    g_q2 = bool(med_w < 0.3 and med_r < 0.3)
    g_q3 = bool(med_mag >= 5)
    verdict = ('G_L4_NONSPEC_PROTOCOL_LEVEL_AXIS_COMPATIBLE'
               if (g_q1 and g_q2 and g_q3 and a0)
               else ('NONSPEC_CONTENT_REAL' if not (g_q1 and g_q2)
                     else 'PARTIAL_RECONCILIATION'))
    report['q2'] = {'r_axis_w': {k: round(v, 4) for k, v in r_ax_w.items()},
                    'r_axis_r': {k: round(v, 4) for k, v in r_ax_r.items()},
                    'med_w': round(med_w, 4), 'med_r': round(med_r, 4),
                    'pass': g_q2}
    report['q3'] = {'R_mag': {k: round(v, 1) for k, v in rmag.items()},
                    'med': round(med_mag, 1), 'pass': g_q3}
    report['q4'] = q4
    report['verdict'] = verdict
    log(f'GATES Q1={g_q1} Q2={g_q2}(med_w={med_w:.3f},med_r={med_r:.3f}) '
        f'Q3={g_q3}(med_mag={med_mag:.1f}) A0={a0}')
    log(f'VERDICT: {verdict}')
    json.dump(report, open(os.path.join(OUT, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        selftest()
        main()
