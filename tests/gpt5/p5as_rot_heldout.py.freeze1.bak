# -*- coding: utf-8 -*-
"""P5as (3912): L36->L38 rotation operator, held-out redesign (dual-domain).

Fixes P5ar (3911) MACHINERY-FAIL: n<d in-sample ridge interpolation made
R^2=1.0 for any pairing. Protocol: even rows train / odd rows test,
out-of-sample R^2 with mismatched-row and constant baselines. Captures
saved to disk for reuse.
Arms: selftest | smoke | main
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    BATCH, prepare, forward_blocks)
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402
import arith_p5h_glm9_twoobj as P5H  # noqa: E402

OUT = Path('tests/gpt5/result/p5as_rot_heldout')
OUT.mkdir(parents=True, exist_ok=True)

N = 200
LAYERS = (36, 37, 38)
RIDGE = 1e-3
N_PERM = 200


def capture_last(model, prompts, layers=LAYERS):
    """Post-block states at the answer position (last token, right-align)."""
    n = len(prompts)
    out = {L: [] for L in layers}
    with model.t.no_grad():
        for st in range(0, n, BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            top = max(layers)
            for b in range(top + 1):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in layers:
                    for row in range(xb.shape[0]):
                        out[b].append(xb[row, -1].float().cpu().numpy())
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    return {L: np.stack(v) for L, v in out.items()}


def fit_ridge(Xtr, Ytr, lam=RIDGE):
    """Train-row standardization + kernel-trick ridge. Returns a predict
    closure and the weight matrix (standardized-input space)."""
    mu_x, sd_x = Xtr.mean(0), Xtr.std(0) + 1e-8
    mu_y = Ytr.mean(0)
    Xs = (Xtr - mu_x) / sd_x
    Xd = np.concatenate([np.ones((len(Xs), 1)), Xs], 1)
    G = Xd @ Xd.T + lam * np.eye(len(Xd))
    W = Xd.T @ np.linalg.solve(G, Ytr - mu_y)   # (d+1, k)

    def predict(Xte):
        Z = (Xte - mu_x) / sd_x
        Zd = np.concatenate([np.ones((len(Z), 1)), Z], 1)
        return Zd @ W + mu_y
    return predict, W, mu_d_safe(mu_y)


def mu_d_safe(mu_y):
    return mu_y


def oos_r2(dte, pred):
    ss_tot = float(((dte - dte.mean(0)) ** 2).sum())
    return 1.0 - float(((dte - pred) ** 2).sum()) / max(ss_tot, 1e-12)


def heldout_eval(tag, H, seed_off):
    """Even rows train / odd rows test; mismatched-row and constant
    baselines out-of-sample."""
    d = H[38] - H[36]
    X = H[36]
    itr = np.arange(0, len(X), 2)
    ite = np.arange(1, len(X), 2)
    predict, W, mu_d = fit_ridge(X[itr], d[itr])
    r2_lin = oos_r2(d[ite], predict(X[ite]))
    r2_const = oos_r2(d[ite], np.tile(mu_d, (len(ite), 1)))
    # mismatched-row baseline: scramble the test rows' input pairing
    rng = np.random.default_rng(39121 + seed_off)
    r2_perms = []
    for _ in range(N_PERM):
        pm = rng.permutation(len(ite))
        r2_perms.append(oos_r2(d[ite], predict(X[ite][pm])))
    r2_perm = float(np.mean(r2_perms))
    _, S, Vt = np.linalg.svd(W[1:], full_matrices=False)
    eff = float((S.sum() ** 2) / max((S ** 2).sum(), 1e-12))
    rot = r2_lin > r2_const + 0.05 and r2_lin > r2_perm + 0.05
    return dict(tag=tag, r2_oos_lin=round(r2_lin, 4),
                r2_oos_const=round(r2_const, 4),
                r2_oos_mismatch=round(r2_perm, 4),
                eff_rank=round(eff, 2),
                spec_top=[round(float(x), 3) for x in S[:8]],
                rot=bool(rot), W=W, Vt=Vt)


def selftest():
    rng = np.random.default_rng(0)
    # planted linear map: OOS lin >> OOS mismatch/const
    X = rng.standard_normal((300, 400))
    W_true = rng.standard_normal((400, 400)) * 0.5
    d = X @ W_true + 0.1 * rng.standard_normal((300, 400))
    H = {36: X, 38: X + d}
    res = heldout_eval('synth', H, 0)
    # OOS R^2 is sample-limited (n_tr=150 < d=400); the discriminative
    # signal is the gap over the mismatched-row baseline
    assert res['r2_oos_lin'] - res['r2_oos_mismatch'] > 0.3, res
    assert res['rot'], res
    # pure noise displacement: no rotation signal
    H2 = {36: X, 38: X + 0.5 * rng.standard_normal((300, 400))}
    res2 = heldout_eval('synth2', H2, 1)
    assert not res2['rot'], res2
    print('selftest ok', flush=True)


def main(smoke=False):
    n = 24 if smoke else N
    model = Engine()
    try:
        rows_a, _, _ = P5G.gen_add_fewshot(n, seed=39111)
        pr_a = [r['prompt'] for r in rows_a]
        print('arith...', flush=True)
        Ha = capture_last(model, pr_a)
        rows_r, _, _ = P5H.gen_twoobj(n, seed=39112)
        pr_r = [r['prompt'] for r in rows_r]
        print('retrieval...', flush=True)
        Hr = capture_last(model, pr_r)
    finally:
        model.close()
    if not smoke:
        np.savez(OUT / 'captures.npz',
                 a36=Ha[36], a37=Ha[37], a38=Ha[38],
                 r36=Hr[36], r37=Hr[37], r38=Hr[38])

    A = heldout_eval('arith', Ha, 0)
    B = heldout_eval('retr', Hr, 1)
    # cross-domain transfer: W_a applied to retrieval test rows
    da = Ha[38] - Ha[36]
    itr_a = np.arange(0, len(da), 2)
    ite_r = np.arange(1, len(Hr[36]), 2)
    predict_a, _, mu_da = fit_ridge(Ha[36][itr_a], da[itr_a])
    dr = Hr[38] - Hr[36]
    r2_xfer = oos_r2(dr[ite_r], predict_a(Hr[36][ite_r]))
    # operator output-subspace angles (only where rotation confirmed)
    if A['rot'] and B['rot']:
        Ua = A['Vt'][:8]
        Ub = B['Vt'][:8]
        sv = np.linalg.svd(Ua @ Ub.T, compute_uv=False)
        min_ang = float(np.degrees(np.arccos(min(1.0, float(sv.min())))))
    else:
        min_ang = None
    rot = ('ROT-CONTENT-DUAL' if A['rot'] and B['rot'] else
           'ROT-CONTENT-SINGLE' if A['rot'] or B['rot'] else 'DRIFT-ONLY')
    if min_ang is None:
        oper = 'OPER-ND'
    else:
        oper = ('SHARED-OPERATOR' if min_ang < 30 and r2_xfer > 0.8 else
                'DOMAIN-DISTINCT' if min_ang > 60 else 'OPER-MIXED')
    verdict = rot + '|' + oper
    body = dict(phase=3912, verdict=verdict, smoke=smoke,
                prereg='P5AS_ROT_HELDOUT_PREREG_v1.md',
                arith={k: v for k, v in A.items() if k not in ('W', 'Vt')},
                retr={k: v for k, v in B.items() if k not in ('W', 'Vt')},
                transfer_oos_r2=round(float(r2_xfer), 4),
                op_subspace_min_angle=(None if min_ang is None
                                       else round(min_ang, 1)))
    np.savez(OUT / 'operators.npz', W_a=A['W'], W_r=B['W'])
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(body, ensure_ascii=False, indent=1), flush=True)
    print('VERDICT:', verdict, flush=True)
    return body


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    {'selftest': selftest, 'smoke': lambda: main(True),
     'main': lambda: main(False)}[arm]()
