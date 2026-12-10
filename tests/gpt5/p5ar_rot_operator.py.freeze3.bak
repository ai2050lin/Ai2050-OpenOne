# -*- coding: utf-8 -*-
"""P5ar (3911): L36->L38 rotation operator estimation, dual-domain.

Natural forwards, answer-position captures at L36/37/38; displacement
content-dependence (ridge fit vs constant baseline, row-permutation
null), operator spectra, cross-domain transfer.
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

OUT = Path('tests/gpt5/result/p5ar_rot_operator')
OUT.mkdir(parents=True, exist_ok=True)

N = 200
LAYERS = (36, 37, 38)
RIDGE = 1e-3


def capture_last(model, prompts, layers=LAYERS):
    """Post-block states at the answer position (last token)."""
    t = model.t
    n = len(prompts)
    out = {L: [] for L in layers}
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk])
            top = max(layers)
            for b in range(top + 1):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in layers:
                    for row in range(xb.shape[0]):
                        out[b].append(xb[row, -1].float()
                                      .cpu().numpy())
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    return {L: np.stack(v) for L, v in out.items()}


def ridge_fit(X, Y, lam=RIDGE):
    """Standardized ridge with intercept via the kernel trick (n << d:
    solve the n x n Gram system, never the d x d primal). Returns
    predictor and R^2."""
    mu_x, sd_x = X.mean(0), X.std(0) + 1e-8
    mu_y = Y.mean(0)
    Xs = (X - mu_x) / sd_x
    Xd = np.concatenate([np.ones((len(Xs), 1)), Xs], 1)
    Yc = Y - mu_y
    G = Xd @ Xd.T + lam * np.eye(len(Xd))       # (n, n)
    W = Xd.T @ np.linalg.solve(G, Yc)           # (d+1, k)
    pred = Xd @ W + mu_y
    ss_res = float(((Y - pred) ** 2).sum())
    ss_tot = float(((Y - Y.mean(0)) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return pred, r2, W


def selftest():
    rng = np.random.default_rng(0)
    # ridge_fit recovers a planted linear map
    X = rng.standard_normal((300, 50))
    W_true = rng.standard_normal((50, 40)) * 0.5
    Y = X @ W_true + 0.1 * rng.standard_normal((300, 40))
    _, r2, _ = ridge_fit(X, Y)
    assert r2 > 0.95, r2
    # row-permutation null destroys the gain
    perm = rng.permutation(300)
    _, r2p, _ = ridge_fit(X, Y[perm])
    assert r2p < r2 - 0.3, (r2, r2p)
    # constant-baseline R2 for pure-noise Y is ~0
    _, r2c, _ = ridge_fit(np.ones((300, 1)), Y)
    assert abs(r2c) < 1e-6
    # capture_last smoke on tiny batch
    model = Engine()
    try:
        H = capture_last(model, ['1+1=?答：2', '2+2=?答：4'], layers=(36, 38))
        assert H[36].shape == (2, 4096) and H[38].shape == (2, 4096)
        assert np.linalg.norm(H[38][0] - H[36][0]) > 0
    finally:
        model.close()
    print('selftest ok', flush=True)


def analyze_domain(tag, H):
    d = H[38] - H[36]
    X = H[36]
    _, r2_lin, W = ridge_fit(X, d)
    _, r2_const, _ = ridge_fit(np.ones((len(X), 1)), d)
    gain = r2_lin - r2_const
    # row-permutation null for the gain
    rng = np.random.default_rng(39113 if tag == 'arith' else 39114)
    gains = []
    for _ in range(1000):
        perm = rng.permutation(len(X))
        _, r2p, _ = ridge_fit(X[perm], d)
        _, r2cp, _ = ridge_fit(np.ones((len(X), 1)), d[perm])
        gains.append(r2p - r2cp)
    gains = np.asarray(gains)
    p_g = float((gains >= gain - 1e-12).mean())
    _, S, Vt = np.linalg.svd(W[1:], full_matrices=False)
    eff = float((S.sum() ** 2) / max((S ** 2).sum(), 1e-12))
    return dict(tag=tag, r2_lin=round(r2_lin, 4),
                r2_const=round(r2_const, 4), gain=round(gain, 4),
                p_gain=round(p_g, 4), eff_rank=round(eff, 2),
                spec_top=[round(float(x), 2) for x in S[:8]],
                Vt=Vt, W=W)


def main(smoke=False):
    n = 24 if smoke else N
    model = Engine()
    try:
        rows_a, _, _ = P5G.gen_add_fewshot(n, seed=39111)
        pr_a = [r['prompt'] for r in rows_a]
        print('arith floor...', flush=True)
        Ha = capture_last(model, pr_a)
        rows_r, _, _ = P5H.gen_twoobj(n, seed=39112)
        pr_r = [r['prompt'] for r in rows_r]
        print('retrieval...', flush=True)
        Hr = capture_last(model, pr_r)
    finally:
        model.close()

    A = analyze_domain('arith', Ha)
    B = analyze_domain('retr', Hr)
    # cross-domain transfer
    dA = Ha[38] - Ha[36]
    dBr = Hr[38] - Hr[36]
    mu_x, sd_x = Ha[36].mean(0), Ha[36].std(0) + 1e-8
    Xb = (Hr[36] - mu_x) / sd_x
    Xbd = np.concatenate([np.ones((len(Xb), 1)), Xb], 1)
    pred_b = Xbd @ A['W'] + dA.mean(0)
    r2_ba = 1.0 - float(((dBr - pred_b) ** 2).sum()) / max(
        float(((dBr - dBr.mean(0)) ** 2).sum()), 1e-12)
    transfer = r2_ba / max(B['r2_lin'], 1e-12)
    # operator subspace principal angles (top-8 left sing vectors)
    _, _, Va = np.linalg.svd(A['W'][1:], full_matrices=False)
    _, _, Vb = np.linalg.svd(B['W'][1:], full_matrices=False)
    Ua, Ub = Va[:8], Vb[:8]
    sv = np.linalg.svd(Ua @ Ub.T, compute_uv=False)
    min_ang = float(np.degrees(np.arccos(min(1.0, float(sv.min())))))
    rot_a = A['gain'] > 0.05 and A['p_gain'] < 0.01
    rot_b = B['gain'] > 0.05 and B['p_gain'] < 0.01
    rot = ('ROT-CONTENT-DUAL' if rot_a and rot_b else
           'ROT-CONTENT-SINGLE' if rot_a or rot_b else 'DRIFT-ONLY')
    oper = ('SHARED-OPERATOR' if min_ang < 30 and transfer > 0.8 else
            'DOMAIN-DISTINCT' if min_ang > 60 else 'OPER-MIXED')
    verdict = rot + '|' + oper
    body = dict(phase=3911, verdict=verdict, smoke=smoke,
                prereg='P5AR_ROT_OPERATOR_PREREG_v1.md',
                arith={k: v for k, v in A.items()
                       if k not in ('Vt', 'W')},
                retr={k: v for k, v in B.items()
                      if k not in ('Vt', 'W')},
                transfer=round(float(transfer), 4),
                r2_transfer=round(float(r2_ba), 4),
                op_subspace_min_angle=round(min_ang, 1))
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
