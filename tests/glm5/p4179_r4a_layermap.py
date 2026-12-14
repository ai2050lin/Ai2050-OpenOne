# -*- coding: utf-8 -*-
"""P4179: R4a per-layer linear map + fixed-plane test (R-line, zero GPU).

P4032 established: suffix-frame class evidence attenuates to ~37% by L39
and re-encodes ~87 deg away from the direct (Q0) class signal.  This
phase measures whether that propagation is (a) a per-layer LINEAR map
(honest LOO ridge in a top-16 subspace, n=36 entities) and (b) a
FIXED-PLANE rotation (top-2 energy of the trajectory; adjacent-increment
plane normals).  T-line interface: this fit is the prerequisite for the
D2 centroid re-exam (axis x conversion-matrix two-factor design).
Stages: selftest | main.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4179_r4a_layermap')
SRC24 = os.path.join(HERE, 'result', 'p4024_eqsuf')
P4032_RES = os.path.join(HERE, 'result', 'p4032_shrink',
                         'report_main.json')
ARMS24 = ['FILL', 'NEUT', 'ASRT', 'COMM']
SEED = 4179
K_SUB = 16
RIDGE_REL = 1e-2
LATE_FROM = 20

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def run_selftest():
    rng = np.random.RandomState(SEED)
    # CPU: ridge-LOO on synthetic linear system recovers the truth
    W = rng.standard_normal((4, 6)).astype(np.float32)
    X = rng.standard_normal((50, 4)).astype(np.float32)
    Y = X @ W + 0.01 * rng.standard_normal((50, 6)).astype(np.float32)
    # fit on 49, predict 1 (full-rank here, just checks pipeline)
    Wf, *_ = np.linalg.lstsq(X[:49], Y[:49], rcond=None)
    pred = X[49:] @ Wf
    cosv = float((pred * Y[49]).sum()
                 / (np.linalg.norm(pred) * np.linalg.norm(Y[49]) + 1e-12))
    assert cosv > 0.95, cosv
    # CPU: plane normal orthonogonality
    a, b = rng.standard_normal(8), rng.standard_normal(8)
    n = np.cross(a, b)
    assert abs(n @ a) < 1e-8 and abs(n @ b) < 1e-8
    # frozen npy present
    st = np.load(os.path.join(SRC24, 'states_all_layers.npy'),
                 mmap_mode='r')
    assert st.shape == (40, 360, 4096), st.shape
    log('selftest PASS (lstsq/normal/npy)')
    return True


def loo_ridge_cos(X, Y, k, rel):
    """LOO mean cos: fit top-k-subspace ridge on n-1, predict held-out."""
    n = X.shape[0]
    ux, sx, vtx = np.linalg.svd(X, full_matrices=False)
    B = vtx[:k].T                                    # (W,k)
    Z = X @ B                                        # (n,k)
    Yb = Y @ B                                       # (n,k) target in subsp
    alpha = rel * float((Z ** 2).sum() / max(Z.shape))
    cos_list = []
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        Zt, Yt = Z[m], Yb[m]
        G = Zt.T @ Zt + alpha * np.eye(k)
        Wl = np.linalg.solve(G, Zt.T @ Yt)            # (k,k)
        pz = Z[i] @ Wl                                # (k,)
        # reconstruct in k-subspace and compare to true Y projected
        # honest metric: cos in the k-subspace between predicted and true
        ty = Yb[i]
        c = float((pz * ty).sum()
                  / (np.linalg.norm(pz) * np.linalg.norm(ty) + 1e-12))
        cos_list.append(max(-1.0, min(1.0, c)))
    return float(np.mean(cos_list))


def run_main():
    t0 = time.time()
    st = np.load(os.path.join(SRC24, 'states_all_layers.npy'))
    m24 = json.loads(open(os.path.join(SRC24, 'materials.json'),
                          encoding='utf-8').read())
    keys24 = sorted(m24['sentences'].keys())
    S24 = {kk: st[:, i] for i, kk in enumerate(keys24)}
    m20 = json.loads(open(os.path.join(HERE, 'result', 'p4020_cone_src',
                                       'materials.json'),
                          encoding='utf-8').read())
    e2c = {p_['e']: p_['c'] for p_ in m20['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    L = st.shape[0]

    # entity-level diffs: (arm, e, layer, W)
    D = {}
    for a in ARMS24 + ['Q0']:
        D[a] = np.stack([S24[f'{a}ISA|{e}'] - S24[f'{a}BASE|{e}']
                         for e in es])                # (36, L, W)
    log(f'diffs built: {len(ARMS24) + 1} arms x {len(es)} entities')

    # ---- C: G-RM0 replicate P4032 ---------------------------------------
    ref = json.load(open(P4032_RES, encoding='utf-8'))
    rm0 = {'ratio_L39': {}, 'align39_deg': {}}
    for a in ARMS24:
        # ratio_L39 per P4032: class_amp(suffix)/class_amp(Q0) at L39
        def class_amp(arm, Lp):
            ds = []
            for c in classes:
                ce = [e for e in es if e2c[e] == c]
                d = np.mean([D[arm][es.index(e)][Lp] for e in ce], axis=0)
                ds.append(float(np.linalg.norm(d)))
            return float(np.median(ds))
        r39 = class_amp(a, L - 1) / max(class_amp('Q0', L - 1), 1e-12)
        rm0['ratio_L39'][a] = r39
        # align39 per P4032: median over classes of angle(suffix cls-mean,
        # Q0 cls-mean) at L39
        vals = []
        for c in classes:
            ce = [e for e in es if e2c[e] == c]
            d_f = np.mean([D[a][es.index(e)][L - 1] for e in ce], axis=0)
            d_q = np.mean([D['Q0'][es.index(e)][L - 1] for e in ce], axis=0)
            cosv = float(np.dot(d_f, d_q)
                         / (np.linalg.norm(d_f) * np.linalg.norm(d_q)
                            + 1e-12))
            vals.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
        rm0['align39_deg'][a] = float(np.median(vals))
    ok_ratio = all(abs(rm0['ratio_L39'][a]
                       - ref['g_K3']['ratio_L39'][a]) < 1e-9
                   for a in ARMS24)
    ok_align = all(abs(rm0['align39_deg'][a]
                       - ref['align39_deg'][a]) < 1e-9 for a in ARMS24)
    g_rm0 = bool(ok_ratio and ok_align)
    log(f'G-RM0 ratio={ {a: round(v, 4) for a, v in rm0["ratio_L39"].items()} } '
        f'align={ {a: round(v, 2) for a, v in rm0["align39_deg"].items()} } '
        f'pass={g_rm0}')

    # ---- B: per-layer LOO linear map (FILL, entities) --------------------
    loo_curve = []
    for l in range(LATE_FROM, L - 1):
        X = D['FILL'][:, l, :].astype(np.float64)
        Y = D['FILL'][:, l + 1, :].astype(np.float64)
        loo_curve.append(loo_ridge_cos(X, Y, K_SUB, RIDGE_REL))
    map_mean = float(np.mean(loo_curve))
    log(f'LOO map curve (20..38): '
        f'{[round(c, 3) for c in loo_curve]}')
    log(f'mean LOO cos = {map_mean:.4f}')
    g_rm1 = bool(map_mean >= 0.8)

    # ---- A: fixed-plane tests -------------------------------------------
    plane = {}
    normals_stats = {}
    for a in ARMS24:
        T = D[a].mean(0)                              # (L, W) full mean traj
        # drop near-zero early layers: use layers 5..39 (signal exists)
        Tt = T[5:]
        u, s, vt = np.linalg.svd(Tt, full_matrices=False)
        e2_share = float((s[0] ** 2 + s[1] ** 2) / (s ** 2).sum())
        plane[a] = {'top2_energy': round(e2_share, 4),
                    'top4_energy': round(
                        float((s[:4] ** 2).sum() / (s ** 2).sum()), 4)}
        # curvature-direction alignment: successive increments share the
        # plane iff the component of Delta_l orthogonal to Delta_{l+1}
        # aligns with the analogous component of Delta_{l+2} (v2 fix:
        # in W-dim a 2-vector plane has no single normal vector)
        cur = []
        for l in range(5, L - 2):
            d1, d2, d3 = T[l], T[l + 1], T[l + 2]
            e2 = d2 / (np.linalg.norm(d2) + 1e-12)
            c1 = d1 - (d1 @ e2) * e2
            c2 = d3 - (d3 @ e2) * e2
            n1, n2 = np.linalg.norm(c1), np.linalg.norm(c2)
            if n1 < 1e-8 or n2 < 1e-8:
                continue
            cur.append(abs(float(c1 @ c2 / (n1 * n2))))
        if cur:
            normals_stats[a] = {'mean_curv_cos': round(
                float(np.mean(cur)), 4), 'n_curv': len(cur)}
        else:
            normals_stats[a] = {'mean_curv_cos': None, 'n_curv': 0}
    plane_pool = []
    for a in ARMS24:
        for ci_, c in enumerate(classes):
            ce = [i for i, e in enumerate(es) if e2c[e] == c]
            Tc = D[a][ce].mean(0)[5:]
            u, s, vt = np.linalg.svd(Tc, full_matrices=False)
            plane_pool.append(float((s[0] ** 2 + s[1] ** 2)
                                    / (s ** 2).sum()))
    plane['class_pool_mean_top2'] = round(float(np.mean(plane_pool)), 4)
    mp = [normals_stats[a]['mean_curv_cos'] for a in ARMS24
          if normals_stats[a]['mean_curv_cos'] is not None]
    # per-layer rotation angle (FILL entity-mean trajectory, degrees)
    ang_curve = []
    Tm = D['FILL'].mean(0)
    for l in range(5, L - 1):
        cosv = float(Tm[l] @ Tm[l + 1]
                     / (np.linalg.norm(Tm[l]) * np.linalg.norm(Tm[l + 1])
                        + 1e-12))
        ang_curve.append(round(np.degrees(np.arccos(
            np.clip(cosv, -1, 1))), 2))
    log(f'per-layer angle curve (5..38): {ang_curve}')
    log(f'sum angles L5->L39 = {sum(ang_curve):.1f} deg')
    top2_mean = float(np.mean([plane[a]['top2_energy'] for a in ARMS24]))
    g_rm2 = bool(top2_mean >= 0.8)
    log(f'plane top2 per arm: { {a: plane[a]["top2_energy"] for a in ARMS24} } '
        f'class_pool={plane["class_pool_mean_top2"]:.3f} '
        f'normals_pair_cos={ [round(x, 3) for x in mp] }')

    report = {'phase': 4179, 'model': 'glm', 'seed': SEED,
              'rm0': rm0, 'map': {'loo_curve': [round(c, 4)
                                                for c in loo_curve],
                                  'mean': round(map_mean, 4)},
              'plane': plane, 'normals': normals_stats,
              'angle_curve_L5_L39': ang_curve,
              'angle_sum_deg': round(sum(ang_curve), 1),
              'gates': {'G_RM0_replicate': {'pass': g_rm0},
                        'G_RM1_linear': {'mean_loo_cos': round(map_mean, 4),
                                         'pass': g_rm1},
                        'G_RM2_fixed_plane': {'top2_mean': round(top2_mean, 4),
                                              'pass': g_rm2}}}
    tag_map = 'LINEAR' if g_rm1 else 'NONLINEAR'
    tag_pl = 'FIXED' if g_rm2 else 'WANDER'
    report['verdict'] = (f'R4A_RM0_{"1" if g_rm0 else "0"}'
                         f'_MAP_{tag_map}_PLANE_{tag_pl}')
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
