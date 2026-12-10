# -*- coding: utf-8 -*-
"""P3d (Phase 3844): GLM-9B rotation-matrix structure analysis.

P3c proved cross-arm transfer collapse = rigid rotation (ROTATION-ACCOUNTS).
This round characterises the rotation R itself: theta spectrum, concentration
(single-plane vs diffuse), semantic vs orthogonal energy split (log domain),
LOO-class / split-half stability. Pure CPU, zero GPU forward — data is P3c's
archived activations.npz (采一次多次分析).
Prereg: COLOUR_P3D_GLM9_ROTSTRUCT_PREREG_v1.md (research/glm5/docs)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE)]

from unaided_colour_p3c_glm9_procrustes import (  # noqa: E402
    COLORS, centroids, procrustes_R, ortho_err, loo_aligned_acc)

NPZ = REPO / 'tests/gpt5/result/unaided_colour_p3c_glm9_procrustes/activations.npz'
P3C_REPORT = REPO / 'tests/gpt5/result/unaided_colour_p3c_glm9_procrustes/report.json'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3d_glm9_rotstruct'
N1_HAAR, N2_PERM, N3_SHUF = 2000, 200, 200
SMOKE_N1, SMOKE_N23 = 200, 10
SEED = 2026120903
MOD_TOL = 1e-8
ANTI_TOL = 1e-6


# ---------- core machinery (fp64) ----------

def rebuild(Xa, ya, Xb, yb, classes):
    """Recompute the P3c pipeline (subspace projection + Procrustes) and return
    the rotation R plus LOO accs for the consistency gate."""
    Ca = centroids(Xa, ya, classes)
    Cb = centroids(Xb, yb, classes)
    _, sc, Vt = np.linalg.svd(np.concatenate([Ca, Cb], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    P = Vt[:r]
    Xa_p, Xb_p = Xa @ P.T, Xb @ P.T
    Ca_p, Cb_p = Ca @ P.T, Cb @ P.T
    assert np.abs(Ca_p - centroids(Xa_p, ya, classes)).max() < 1e-6
    R = procrustes_R(Ca_p, Cb_p)
    loo = dict(a2b=loo_aligned_acc(Xa_p, ya, Cb_p, classes),
               b2a=loo_aligned_acc(Xb_p, yb, Ca_p, classes))
    return dict(P=P, r=r, Ca_p=Ca_p, Cb_p=Cb_p, Xb_p=Xb_p, R=R, loo=loo)


def spectrum(R):
    """Eigen-angle spectrum of orthogonal R. Complex pairs e^{±iθ} contribute
    θ each (so 2θ² per pair); real +1 -> 0, real -1 -> π. E = Σθ² = ||log R||²_F."""
    lam = np.linalg.eigvals(R.astype(np.float64))
    mod_err = float(np.abs(np.abs(lam) - 1).max())
    th = np.arccos(np.clip(lam.real, -1.0, 1.0))
    th_sorted = np.sort(th)[::-1]
    E = float((th ** 2).sum())
    c1 = float(2 * th_sorted[0] ** 2 / E) if E > 1e-12 else 0.0
    return dict(theta_max=round(float(th_sorted[0]), 4),
                theta=th_sorted.round(4).tolist(),
                E=round(E, 4), c1=round(c1, 4), mod_err=mod_err)


def log_matrix(R):
    """Real antisymmetric log of orthogonal R (det=+1), via eigendecomposition.
    Branch: log(e^{iφ}) = i·arctan2(im, re) — sign of the imaginary part must
    be kept, otherwise conjugate pairs cancel (v1 v1* + v2 v2* is real) and
    L.real collapses to 0."""
    lam, V = np.linalg.eig(R.astype(np.float64))
    mod_err = float(np.abs(np.abs(lam) - 1).max())
    th_signed = np.arctan2(lam.imag, lam.real)
    th = np.abs(th_signed)                              # unsigned angles in [0, π]
    Lc = V @ np.diag(1j * th_signed) @ V.conj().T
    L = Lc.real
    anti = float(np.abs(L + L.T).max())
    return L, th, mod_err, anti


def sem_basis(Ca_p):
    """Basis of the taught-colour axis subspace S (row space of Ca_p) and its
    orthonormal complement, inside the joint subspace."""
    U, s, _ = np.linalg.svd(Ca_p.T, full_matrices=True)
    s_dim = int((s > s.max() * 1e-10).sum())
    QS = U[:, :s_dim].T                                   # (s, r) rows
    QP = U[:, s_dim:].T                                   # (r-s, r) rows
    assert ortho_err(np.concatenate([QS, QP], axis=0)) < 1e-8
    return QS, QP, s_dim


def sem_energy(L, QS, QP):
    """2x2 log-domain rotation energy blocks: how much of the rotation lives
    inside S (colour-axis), crossing, or in the complement (format dirs)."""
    ess = float(np.linalg.norm(QS @ L @ QS.T) ** 2)
    esp = float(np.linalg.norm(QS @ L @ QP.T) ** 2)
    eps_ = float(np.linalg.norm(QP @ L @ QS.T) ** 2)
    epp = float(np.linalg.norm(QP @ L @ QP.T) ** 2)
    tot = float(np.linalg.norm(L) ** 2)
    return dict(ESS=round(ess, 4), ESP=round(esp, 4), EPS=round(eps_, 4), EPP=round(epp, 4),
                total=round(tot, 6), share_S=round(ess / tot, 4) if tot > 1e-12 else 0.0)


def nulls(rb, ya, yb, classes, n1, n23, seed):
    """Three zero distributions on theta_max (+ N3 share_S for the semantic gate).
    N1 Haar SO(r) reference; N2 permute-yb pipeline (primary gate); N3
    correspondence-breaking row shuffle."""
    rng = np.random.default_rng(seed)
    Ca_p, Cb_p, Xb_p = rb['Ca_p'], rb['Cb_p'], rb['Xb_p']
    r = Ca_p.shape[1]
    h1 = []
    for _ in range(n1):
        Q = np.linalg.qr(rng.normal(size=(r, r)))[0]
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        h1.append(spectrum(Q)['theta_max'])
    h2, h2c, h2e = [], [], []
    for _ in range(n23):
        yp = rng.permutation(yb)
        R2 = procrustes_R(Ca_p, centroids(Xb_p, yp, classes))
        s2 = spectrum(R2)
        h2.append(s2['theta_max']); h2c.append(s2['c1']); h2e.append(s2['E'])
    h3, sh3 = [], []
    QS, QP, _ = sem_basis(Ca_p)
    for _ in range(n23):
        perm = rng.permutation(len(classes))
        R3 = procrustes_R(Ca_p[perm], Cb_p)
        h3.append(spectrum(R3)['theta_max'])
        L3, _, _, _ = log_matrix(R3)
        sh3.append(sem_energy(L3, QS, QP)['share_S'])
    return dict(
        n1=dict(p95=round(float(np.percentile(h1, 95)), 4), mean=round(float(np.mean(h1)), 4), n=n1),
        n2=dict(p95=round(float(np.percentile(h2, 95)), 4), mean=round(float(np.mean(h2)), 4),
                c1_p95=round(float(np.percentile(h2c, 95)), 4), c1_mean=round(float(np.mean(h2c)), 4),
                E_p05=round(float(np.percentile(h2e, 5)), 4), E_p95=round(float(np.percentile(h2e, 95)), 4),
                n=n23),
        n3=dict(p95=round(float(np.percentile(h3, 95)), 4), mean=round(float(np.mean(h3)), 4),
                shareS_p95=round(float(np.percentile(sh3, 95)), 4), n=n23))


def loo_R_stability(Ca_p, Cb_p, k):
    """Leave-one-class-out rotation matrices: theta spectrum drift and ||R_c-R||."""
    R = procrustes_R(Ca_p, Cb_p)
    tmax, dist = [], []
    for c in range(k):
        m = np.ones(k, dtype=bool); m[c] = False
        Rc = procrustes_R(Ca_p[m], Cb_p[m])
        tmax.append(spectrum(Rc)['theta_max'])
        dist.append(float(np.linalg.norm(Rc - R)))
    return dict(theta_max_range=[round(min(tmax), 4), round(max(tmax), 4)],
                dist_max=round(max(dist), 4))


def split_half_intra(X, y, classes):
    """Stratified odd/even same-arm rotation baseline: expected near-identity."""
    seen, i1, i2 = {}, [], []
    for i, lab in enumerate(y):
        c = seen.get(lab, 0); seen[lab] = c + 1
        (i1 if c % 2 == 0 else i2).append(i)
    C1 = centroids(X[np.array(i1)], y[np.array(i1)], classes)
    C2 = centroids(X[np.array(i2)], y[np.array(i2)], classes)
    return spectrum(procrustes_R(C1, C2))


# ---------- verdict ----------

def verdict_from(c1, E, n2):
    """v1.3: concentration vs the N2 pipeline null is the primary statistic.
    N2 noise itself produces diffuse large rotations, so theta_max cannot gate
    directionally; c1 (share of rotation energy in the top plane) can."""
    if E < n2['E_p05']:
        return 'R-TRIVIAL'
    if c1 > n2['c1_p95']:
        return 'R-CONCENTRATED'
    if c1 < 0.3:
        return 'R-DIFFUSE'
    return 'R-INTERMEDIATE'


def report(vname):
    if vname == 'R-TRIVIAL':
        return ('R-TRIVIAL：旋转能量低于置换管线 E 的 p05——与 P3c 对齐增益矛盾，须一致性审查（预注册 halt 条款）。')
    if vname == 'R-CONCENTRATED':
        return ('R-CONCENTRATED（E1）：集中度 c1 超置换管线 c1 零分布 p95——旋转能量集中于少数主平面，'
                '「坐标架」是低维几何对象。')
    if vname == 'R-DIFFUSE':
        return ('R-DIFFUSE（E1）：集中度低（c1<0.3）且不超零分布——坐标架为弥散全局正交重排，非低维对象。')
    return 'R-INTERMEDIATE（D16）：c1∈[0.3,null) 且能量不小，单平面与弥散之间，剖面如实并列。'


def selftest():
    rng = np.random.default_rng(3)
    r = 22
    # 1) known planar rotation -> theta_max recovery, c1 ~ 1
    a = 0.8
    Rk = np.eye(r)
    Rk[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    sp = spectrum(Rk)
    assert abs(sp['theta_max'] - a) < 0.02 and sp['c1'] >= 0.95, sp
    L, th, me, anti = log_matrix(Rk)
    assert me < MOD_TOL and anti < ANTI_TOL, (me, anti)
    assert abs(sp['E'] - float(np.linalg.norm(L) ** 2)) < 1e-4 * max(1.0, sp['E'])
    print(f"SELFTEST-1 planar rotation ok (theta_max={sp['theta_max']}, c1={sp['c1']})")
    # 2) log-domain semantic split: rotation confined to S. Synthetic Ca_p has
    #    row space = span(e_0..e_10) (zero-padded), so S is the first 11 axes.
    Ca_syn = np.concatenate([rng.normal(0, 1, (11, 11)), np.zeros((11, 11))], axis=1)
    QS, QP, sdim = sem_basis(Ca_syn)
    assert sdim == 11
    Ls = np.zeros((r, r)); Ls[0, 1] = a; Ls[1, 0] = -a
    e = sem_energy(Ls, QS, QP)
    assert e['share_S'] > 0.99, e
    e0 = sem_energy(np.zeros((r, r)), QS, QP)
    assert e0['total'] == 0.0 and e0['share_S'] == 0.0
    # rotation confined to the complement must have share_S ~ 0
    Lp = np.zeros((r, r)); Lp[12, 13] = a; Lp[13, 12] = -a
    ep = sem_energy(Lp, QS, QP)
    assert ep['share_S'] < 1e-6, ep
    print(f"SELFTEST-2 semantic split ok (in-S share={e['share_S']}, in-P share={ep['share_S']}, identity total=0)")
    # 3) Haar diffuse
    Q = np.linalg.qr(rng.normal(size=(r, r)))[0]
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    sp2 = spectrum(Q)
    assert sp2['c1'] < 0.3, sp2['c1']
    print(f"SELFTEST-3 Haar diffuse ok (c1={sp2['c1']}, theta_max={sp2['theta_max']})")
    # 4) identity -> trivial branch reachable (E below null p05)
    sp0 = spectrum(np.eye(r))
    assert sp0['E'] < 1e-12 and sp0['theta_max'] == 0.0
    n2f = {'E_p05': 1.0, 'c1_p95': 0.5}
    assert verdict_from(0.0, 1e-9, n2f) == 'R-TRIVIAL'
    for c1, E, exp in [(0.9, 5.0, 'R-CONCENTRATED'), (0.2, 5.0, 'R-DIFFUSE'),
                       (0.4, 5.0, 'R-INTERMEDIATE')]:
        assert verdict_from(c1, E, n2f) == exp, (c1, E, verdict_from(c1, E, n2f))
        assert isinstance(report(exp), str)
    print('SELFTEST-4 trivial + verdict branches ok')
    # 5) end-to-end synthetic: shared config + embedded rotation -> pipeline runs,
    #    R orthogonal, aligned LOO recovers 1.0
    d_, k = 64, 11
    cents = rng.normal(0, 1, (k, d_)) * 4
    Xa = np.concatenate([cents[c] + rng.normal(0, .05, (10, d_)) for c in range(k)])
    ya = np.repeat(np.arange(k), 10)
    Qe = np.linalg.qr(rng.normal(size=(d_, d_)))[0]
    if np.linalg.det(Qe) < 0:
        Qe[:, 0] *= -1.0
    Xb = np.concatenate([(cents[c] + rng.normal(0, .05, (10, d_))) @ Qe.T for c in range(k)])
    yb = ya.copy()
    rb = rebuild(Xa, ya, Xb, yb, list(range(k)))
    assert rb['loo']['a2b'] == 1.0, rb['loo']
    assert ortho_err(rb['R']) < 1e-8
    sp3 = spectrum(rb['R'])
    nl = nulls(rb, ya, yb, list(range(k)), n1=100, n23=20, seed=7)
    st = loo_R_stability(rb['Ca_p'], rb['Cb_p'], k)
    sh = split_half_intra(Xa, ya, list(range(k)))
    assert all(isinstance(v, (int, float, list, dict)) for v in (sp3, nl, st, sh))
    print(f"SELFTEST-5 end-to-end ok (loo=1.0, theta_max={sp3['theta_max']}, "
          f"n2_p95={nl['n2']['p95']}, intra_split c1={sh['c1']})")
    print('P3D-SELFTEST-OK')


def main(smoke=False):
    n1 = SMOKE_N1 if smoke else N1_HAAR
    n23 = SMOKE_N23 if smoke else N2_PERM
    d = np.load(NPZ, allow_pickle=False)
    assert d['H_base_L39'].shape == (128, 4096)
    classes = list(COLORS)
    ya = d['ta_base'].astype(str)
    yb = d['ta_conflict'].astype(str)
    assert sorted(set(ya)) == sorted(classes) and sorted(set(yb)) == sorted(classes)
    p3c = json.load(open(P3C_REPORT, encoding='utf-8'))
    tech, res = {}, {}
    for ln, (ka, kb) in (('L39', ('H_base_L39', 'H_conflict_L39')),
                         ('L20', ('H_base_L20', 'H_conflict_L20'))):
        rb = rebuild(d[ka], ya, d[kb], yb, classes)
        for dirn in ('a2b', 'b2a'):
            tech[f'consistency_{ln}_{dirn}'] = round(abs(rb['loo'][dirn] - p3c['detail'][ln]['loo'][dirn]), 4)
        assert max(v for k, v in tech.items() if f'_{ln}_' in k) <= 0.01, (ln, tech)
        assert rb['r'] == p3c['detail'][ln]['tech']['subspace_dim'], (rb['r'], p3c['detail'][ln]['tech'])
        R = rb['R']
        assert ortho_err(R) < MOD_TOL, 'R not orthogonal'
        sp = spectrum(R)
        assert sp['mod_err'] < MOD_TOL, sp['mod_err']
        L, th, mod_err, anti = log_matrix(R)
        assert mod_err < MOD_TOL and anti < ANTI_TOL, (mod_err, anti)
        assert abs(sp['E'] - float(np.linalg.norm(L) ** 2)) < 1e-4 * max(1.0, sp['E'])
        QS, QP, sdim = sem_basis(rb['Ca_p'])
        assert sdim == len(classes), sdim
        en = sem_energy(L, QS, QP)
        nl = nulls(rb, ya, yb, classes, n1, n23, SEED + (0 if ln == 'L39' else 1))
        st = loo_R_stability(rb['Ca_p'], rb['Cb_p'], len(classes))
        sh_a = split_half_intra(d[ka] @ rb['P'].T, ya, classes)
        res[ln] = dict(spectrum=sp, sem_energy=en, nulls=nl, loo_R=st,
                       split_half_intra=dict(theta_max=sh_a['theta_max'], c1=sh_a['c1']),
                       loo=rb['loo'], subspace_dim=rb['r'])
        print(f"{ln}: theta_max={sp['theta_max']} c1={sp['c1']} E={sp['E']} "
              f"n2_p95={nl['n2']['p95']} share_S={en['share_S']} (n3_p95={nl['n3']['shareS_p95']})", flush=True)
    vname = verdict_from(res['L39']['spectrum']['c1'], res['L39']['spectrum']['E'],
                         res['L39']['nulls']['n2'])
    vmsg = report(vname)
    eclass = {'R-TRIVIAL': 'HALT', 'R-CONCENTRATED': 'E1', 'R-DIFFUSE': 'E1', 'R-INTERMEDIATE': 'D16'}[vname]
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke, tech=tech, detail=res,
               prereg='COLOUR_P3D_GLM9_ROTSTRUCT_PREREG_v1.md',
               upstream='P3c (3843) ROTATION-ACCOUNTS: transfer collapse = rigid rotation',
               next_step='若 R-CONCENTRATED → 提取主旋转平面与色轴/格式方向的关系；若 R-DIFFUSE → 坐标架为全局对象')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3D-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3d done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
