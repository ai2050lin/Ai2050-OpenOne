# -*- coding: utf-8 -*-
"""P6e (3909): tree-gate v2 revision, offline re-verdict of P6c.

Theta-primary gate (drop |cos|-diff conjunct) + cross-suppression
secondary criterion. Double-seed null for seed robustness. No forward.
Arms: selftest | reverify
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tests/gpt5')
from p6b_isa_tree_quant import (sib_vectors, min_principal_angle)  # noqa: E402
from p6c_isa_expanded import parent_axis_and_within_g  # noqa: E402

OUT = Path('tests/gpt5/result/p6e_gate_v2')
OUT.mkdir(parents=True, exist_ok=True)

N_PERM = 20000
SEED_A = 39081   # reuse of P6d
SEED_B = 39091   # fresh


def full_cross(C0, gl):
    """Mean |cos| over ALL cross-group contrast pairs (216)."""
    sib, groups = sib_vectors(C0, gl)
    V = [np.stack(sib[g]).astype(np.float64) for g in groups]
    c = []
    for a in range(len(V)):
        for b in range(a + 1, len(V)):
            c += list(np.abs(V[a] @ V[b].T).ravel())
    return float(np.mean(c))


def null_gen(C0, gl, seed):
    rng = np.random.default_rng(seed)
    thetas, crosses = [], []
    for _ in range(N_PERM):
        p = rng.permutation(gl)
        u, Sw, _ = parent_axis_and_within_g(C0, p)
        thetas.append(min_principal_angle(Sw, u))
        crosses.append(full_cross(C0, p))
    return np.asarray(thetas), np.asarray(crosses)


def selftest():
    rng = np.random.default_rng(0)
    z = np.load('tests/gpt5/result/p6c_isa_expanded/native_states.npz')
    C0 = z['C0'].astype(np.float64)
    gl = z['g_of_l1']
    # full_cross finite and in [0, 1]
    c_obs = full_cross(C0, gl)
    assert 0.0 < c_obs < 1.0, c_obs
    # small-nperm sanity on synthetic data with planted tree structure
    # (exact, noise-free): groups at distinct magnitudes along e_0..e_3
    # (non-degenerate parent axis), sibling contrasts along e_4+g.
    # 64-dim space: Sw row space = {e_4..e_7} (4-dim), u in span{e_0..3}
    # -> theta=90 exact; random partitions pull u into the contrast span.
    Q = np.eye(64)
    rows, gl_s = [], []
    for g in range(4):
        for j in range(4):
            rows.append((5 + g) * Q[:, g]
                        + (j - 1.5) * 2 * Q[:, 4 + g])
            gl_s.append(g)
    Cs = np.stack(rows)
    Cs -= Cs.mean(0, keepdims=True)
    gl_s = np.asarray(gl_s)
    u, Sw, _ = parent_axis_and_within_g(Cs, gl_s)
    th = min_principal_angle(Sw, u)
    assert th > 85.0, th
    tn, cn = null_gen(Cs, gl_s, 7)
    assert float(np.percentile(tn, 95)) < th - 5.0
    cs_cross = full_cross(Cs, gl_s)
    assert cs_cross < float(np.percentile(cn, 5)), (cs_cross,)
    print('selftest ok', flush=True)


def reverify():
    z = np.load('tests/gpt5/result/p6c_isa_expanded/native_states.npz')
    C0 = z['C0'].astype(np.float64)
    gl = z['g_of_l1']
    # observed statistics (P6d machinery)
    u, Sw, _ = parent_axis_and_within_g(C0, gl)
    theta_obs = float(min_principal_angle(Sw, u))
    cross_obs = full_cross(C0, gl)

    th_a, cr_a = null_gen(C0, gl, SEED_A)
    th_b, cr_b = null_gen(C0, gl, SEED_B)

    def gate(th_n, cr_n):
        n95 = float(np.percentile(th_n, 95))
        p_th = float((th_n >= theta_obs - 1e-9).mean())
        c5 = float(np.percentile(cr_n, 5))
        tree = (theta_obs >= n95 + 5.0) and (p_th < 0.01)
        supp = cross_obs < c5
        return tree, supp, n95, p_th, c5

    t_a, s_a, n95_a, p_a, c5_a = gate(th_a, cr_a)
    t_b, s_b, n95_b, p_b, c5_b = gate(th_b, cr_b)
    robust = t_a and t_b and s_a and s_b
    if robust:
        v = ('TREE-ROBUST-V2|CROSS-SUPPRESSED' if (s_a and s_b)
             else 'TREE-ROBUST-V2|SEED-FRAGILE-CROSS')
    elif not (t_a and t_b):
        v = 'TREE-NULL-V2|SEED-FRAGILE-THETA'
    else:
        v = 'TREE-ROBUST-V2|CROSS-NOTSUPPRESSED'
    # P6c frozen gates carried over (3907 report.json)
    p6c = json.loads((Path('tests/gpt5/result/p6c_isa_expanded')
                      / 'report.json').read_text(encoding='utf-8'))
    body = dict(
        phase=3909, prereg='P6E_GATE_V2_PREREG_v1.md',
        obs=dict(theta=round(theta_obs, 2), cross=round(cross_obs, 4)),
        seed_a=dict(n95=round(n95_a, 2), p=round(p_a, 5),
                    cross5=round(c5_a, 4), tree=t_a, supp=s_a),
        seed_b=dict(n95=round(n95_b, 2), p=round(p_b, 5),
                    cross5=round(c5_b, 4), tree=t_b, supp=s_b),
        carried=p6c['verdict'], plane_ok=p6c['geometry']['plane_ok'],
        patch=p6c['patch']['arms'], verdict_v2=v)
    (OUT / 'report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(body, ensure_ascii=False, indent=1), flush=True)
    print('VERDICT-V2:', v, flush=True)
    return body


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    {'selftest': selftest, 'reverify': reverify}[arm]()
