# -*- coding: utf-8 -*-
"""P6d (3908): diff-margin anatomy, fully offline on native_states.npz.

Decomposes the marginal diff gate of P6c into: combinatorial contrast-
subspace baseline vs genuine shared-subaxis signal. No model forward.
Arms: selftest | analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tests/gpt5')
from p6b_isa_tree_quant import sib_vectors, cs_stats  # noqa: E402
from p6c_isa_expanded import parent_axis_and_within_g  # noqa: E402

OUT = Path('tests/gpt5/result/p6d_diff_anatomy')
OUT.mkdir(parents=True, exist_ok=True)

N_PERM = 20000
SEED = 39081
D = 4096


def within_cross_full(C0, gl):
    """Full-pair cs stats: within = same-group contrast |cos| pairs
    (4xC(6,2)=60), cross = all cross-group contrast pairs (216).
    Frozen cs_stats (groups[0]x[1] only) also reported for reference."""
    sib, groups = sib_vectors(C0, gl)
    V = [np.stack(sib[g]) for g in groups]
    w = []
    for v in V:
        G = np.abs(v @ v.T)
        iu = np.triu_indices(len(v), 1)
        w += list(G[iu])
    c = []
    for a in range(len(V)):
        for b in range(a + 1, len(V)):
            G = np.abs(V[a] @ V[b].T)
            c += list(G.ravel())
    w_fr = float(np.mean(w))
    c_fr = float(np.mean(c))
    w_fz, c_fz, _ = cs_stats(C0, gl)
    return w_fr, c_fr, w_fz, c_fz


def noise_baseline(n_rep=20000, seed=0):
    """|cos| baseline of contrast pairs from a random 4-tuple in d=4096."""
    rng = np.random.default_rng(seed)
    ws, cs = [], []
    for _ in range(n_rep):
        X = rng.standard_normal((4, D))
        X -= X.mean(0, keepdims=True)
        V = []
        for a in range(4):
            for b in range(a + 1, 4):
                v = X[a] - X[b]
                V.append(v / max(float(np.linalg.norm(v)), 1e-12))
        V = np.stack(V)
        G = np.abs(V @ V.T)
        iu = np.triu_indices(6, 1)
        ws.append(float(np.mean(G[iu])))
        # cross baseline: random contrast pairs from disjoint tuples
        Y = rng.standard_normal((4, D))
        Y -= Y.mean(0, keepdims=True)
        W = []
        for a in range(4):
            for b in range(a + 1, 4):
                v = Y[a] - Y[b]
                W.append(v / max(float(np.linalg.norm(v)), 1e-12))
        W = np.stack(W)
        cs.append(float(np.mean(np.abs(V @ W.T))))
    return np.asarray(ws), np.asarray(cs)


def group_subaxes(C0, gl):
    """Per-group shared subaxis (PC1 of the 6 sibling contrasts)."""
    sib, groups = sib_vectors(C0, gl)
    axes, resid = {}, {}
    for g in groups:
        V = np.stack(sib[g]).astype(np.float64)
        _, _, Vt = np.linalg.svd(V, full_matrices=False)
        v = Vt[0] / max(float(np.linalg.norm(Vt[0])), 1e-12)
        axes[g] = v
        proj = (V @ v)[:, None] * v[None, :]
        resid[g] = V - proj
    return axes, resid, groups


def selftest():
    rng = np.random.default_rng(0)
    # within_cross_full reproduces frozen cs_stats within on 2 groups
    C = rng.standard_normal((8, 256))
    C -= C.mean(0, keepdims=True)
    gl = np.repeat([0, 1], 4)
    _, _, w_fz, _ = within_cross_full(C, gl)
    w_chk, _, _ = cs_stats(C, gl)
    assert abs(w_fz - w_chk) < 1e-10, (w_fz, w_chk)
    # noise baseline: within baseline well above cross baseline
    wb, cb = noise_baseline(300, seed=1)
    assert wb.mean() > 0.25, wb.mean()
    assert cb.mean() < 0.05, cb.mean()
    # group_subaxes: residuals orthogonal to axis
    z = np.load('tests/gpt5/result/p6c_isa_expanded/native_states.npz')
    C0, gl16 = z['C0'], z['g_of_l1']
    axes, resid, groups = group_subaxes(C0, gl16)
    for g in groups:
        R = resid[g]
        assert float(np.abs(R @ axes[g]).max()) < 1e-5
        # unit axis
        assert abs(float(axes[g] @ axes[g]) - 1.0) < 1e-10
    print('selftest ok', flush=True)


def analyze():
    z = np.load('tests/gpt5/result/p6c_isa_expanded/native_states.npz')
    C0 = z['C0'].astype(np.float64)
    gl = z['g_of_l1']
    rng = np.random.default_rng(SEED)

    # ---- frozen-machinery permutation null (full-pair stats) ----
    null_w, null_c, null_w_fz = [], [], []
    for _ in range(N_PERM):
        p = rng.permutation(gl)
        w, c, w_fz, _ = within_cross_full(C0, p)
        null_w.append(w)
        null_c.append(c)
        null_w_fz.append(w_fz)
    null_w = np.asarray(null_w)
    null_c = np.asarray(null_c)
    null_w_fz = np.asarray(null_w_fz)

    w_obs, c_obs, w_fz_obs, _ = within_cross_full(C0, gl)
    p_within = float((null_w >= w_obs - 1e-12).mean())
    p_cross = float((null_c >= c_obs - 1e-12).mean())

    # ---- pure-noise combinatorial baseline ----
    wb, cb = noise_baseline(N_PERM, seed=SEED + 1)

    # ---- component decomposition ----
    axes, resid, groups = group_subaxes(C0, gl)
    # within residual |cos| pairs
    res_within = []
    for g in groups:
        R = resid[g]
        G = np.abs(R @ R.T)
        iu = np.triu_indices(len(R), 1)
        res_within += list(G[iu])
    res_within = float(np.mean(res_within))
    # shared-axis signed consistency within group (contrast pairs share v_g)
    sib, _ = sib_vectors(C0, gl)
    signed = []
    for g in groups:
        V = np.stack(sib[g])
        s = V @ axes[g]
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                signed.append(float(np.sign(s[a]) * np.sign(s[b])))
    axis_agree = float(np.mean(signed))
    # cross-group subaxis |cos|
    ax_cross = [abs(float(axes[groups[a]] @ axes[groups[b]]))
                for a in range(4) for b in range(a + 1, 4)]
    ax_cross = float(np.mean(ax_cross))
    ax_cross_max = float(np.max(ax_cross)) if False else max(
        abs(float(axes[groups[a]] @ axes[groups[b]]))
        for a in range(4) for b in range(a + 1, 4))
    noise_cross_floor = float(np.sqrt(2 / (np.pi * D)))

    # theta null regeneration (frozen machinery, reproducibility check)
    from p6b_isa_tree_quant import min_principal_angle
    theta_obs = None
    u, Sw, _ = parent_axis_and_within_g(C0, gl)
    theta_obs = min_principal_angle(Sw, u)
    thetas = []
    for _ in range(N_PERM):
        p = rng.permutation(gl)
        u2, Sw2, _ = parent_axis_and_within_g(C0, p)
        thetas.append(min_principal_angle(Sw2, u2))
    thetas = np.asarray(thetas)
    p_theta = float((thetas >= theta_obs - 1e-9).mean())

    body = dict(
        phase=3908, prereg='P6D_DIFF_ANATOMY_PREREG_v1.md',
        obs=dict(within=round(w_obs, 4), cross=round(c_obs, 4),
                 within_frozen=round(w_fz_obs, 4),
                 theta=round(float(theta_obs), 2)),
        null=dict(within_med=round(float(np.median(null_w)), 4),
                  within_n95=round(float(np.percentile(null_w, 95)), 4),
                  cross_med=round(float(np.median(null_c)), 4),
                  cross_n95=round(float(np.percentile(null_c, 95)), 4),
                  theta_n95=round(float(np.percentile(thetas, 95)), 2)),
        p=dict(within=round(p_within, 5), cross=round(p_cross, 5),
               theta=round(p_theta, 5)),
        noise=dict(within_med=round(float(np.median(wb)), 4),
                   within_n95=round(float(np.percentile(wb, 95)), 4),
                   cross_med=round(float(np.median(cb)), 4)),
        decomp=dict(within_resid=round(res_within, 4),
                    axis_agree=round(axis_agree, 4),
                    axis_cross_mean=round(ax_cross, 4),
                    axis_cross_max=round(ax_cross_max, 4),
                    noise_cross_floor=round(noise_cross_floor, 4)),
    )
    # frozen gate verdict logic (attribution, prereg'd)
    base = (float(np.median(wb)) >= 0.30
            and float(np.median(null_w)) >= 0.30
            and (w_obs - float(np.median(null_w))) < 0.10)
    weak_within = p_within > 0.05
    leak = p_cross < 0.05
    attr = [a for a, on in (('BASE', base), ('WITHIN', weak_within),
                            ('CROSS', leak)) if on] or ['NONE']
    body['attribution'] = attr
    np.savez(OUT / 'null_arrays.npz', null_w=null_w, null_c=null_c,
             null_w_fz=null_w_fz, thetas=thetas, noise_w=wb, noise_c=cb)
    (OUT / 'report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(body, ensure_ascii=False, indent=1), flush=True)
    print('ATTRIBUTION:', '|'.join(attr), flush=True)
    return body


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    {'selftest': selftest, 'analyze': analyze}[arm]()
