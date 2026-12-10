# -*- coding: utf-8 -*-
"""P3h (Phase 3849): GLM-9B centered-R rotation-plane anatomy.

P3g (3848) established FRAME-IDENTIFIABLE: after per-arm centering the frame
rotation R is identifiable (c1 marginally above the permuted-yb null). P3e/P3f
showed the mid-layer colour order is conserved across arms (rho 0.85-0.96)
while the two arm axes differ by 74-85 deg. Open question: WHERE does the
rotation energy of R live? In the plane spanned by the two arm colour axes
(u, v) — i.e. the conserved order is remapped by an in-axis-plane rotation —
or in unrelated configuration directions? And is that plane stable across
layers? Zero GPU (P3c npz reuse, L20 + L39).

Known underdetermination (v1.1): 11 centered points constrain at most 10
subspace dims; if the joint centered subspace r > 10, Procrustes completion on
unconstrained dims is arbitrary and dilutes the generator spectrum. All gates
therefore use structure-matched nulls (permuted-yb), never absolute thresholds.
Prereg: COLOUR_P3H_GLM9_RPLANE_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE)]

from unaided_colour_p3c_glm9_procrustes import (  # noqa: E402
    COLORS, centroids, procrustes_R)
from unaided_colour_p3d_glm9_rotstruct import spectrum, log_matrix  # noqa: E402
from unaided_colour_p3g_glm9_frameid import centered_configs, r_spectrum_nulls  # noqa: E402

NPZ = REPO / 'tests/gpt5/result/unaided_colour_p3c_glm9_procrustes/activations.npz'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3h_glm9_rplane'
N_NULL = 200
SMOKE_NULL = 20
SEED = 2026120907
COLLINEAR_EPS = 0.995


# ---------- plane machinery ----------

def plane_overlap(A, B):
    """Frobenius overlap of two plane bases (cols orthonormal), normalised by
    the smaller plane dimension so 2-plane vs 2-plane max = 1."""
    m = min(A.shape[1], B.shape[1])
    return float(np.linalg.norm(A.T @ B, 'fro') ** 2 / m)


def axis_pair_plane(Ca_c, Cb_c):
    """P3e convention: u, v = top singular pair of the centered cross-cov.
    Returns W (orthonormal basis, 2 cols, or 1 col if the pair is collinear),
    the u-v angle, and the axis-share of the cross-cov (profile)."""
    U, s, Vt = np.linalg.svd(Ca_c.T @ Cb_c, full_matrices=False)
    u, v = U[:, 0], Vt[0]
    uv_abs = abs(float(u @ v))
    share = float(s[0] ** 2 / (s ** 2).sum())
    if uv_abs > COLLINEAR_EPS:
        W = u.reshape(-1, 1) / np.linalg.norm(u)
    else:
        W, _ = np.linalg.qr(np.stack([u, v], axis=1))
    return dict(W=W, uv_angle=round(float(np.arccos(np.clip(uv_abs, -1, 1))), 4),
                axis_share=round(share, 4), u=u, v=v)


def gen_plane(L):
    """Principal rotation plane of a skew generator: top-2 singular vectors
    (skew singular values pair up {theta_i, theta_i}; the top pair spans the
    largest-angle plane)."""
    Ul, sl, _ = np.linalg.svd(L)
    tot = float((sl ** 2).sum())
    top2 = float((sl[:2] ** 2).sum())
    return dict(U2=Ul[:, :2], s=sl.round(6).tolist(),
                top2_share=round(top2 / tot, 4) if tot > 1e-12 else 0.0)


def containment(U2, W):
    """Energy of the generator plane inside the axis-pair plane W."""
    t = U2.T @ W
    denom = 2.0 if W.shape[1] == 2 else 1.0
    return float(np.linalg.norm(t, 'fro') ** 2 / denom)


def exp_skew(L):
    """exp of a real skew matrix via eigendecomposition (no scipy). Eigenvalues
    lam = ±i*theta; exp(lam) = e^{±i*theta} lands on the unit circle. (Do NOT
    pre-multiply by 1j: 1j*lam = -theta is real and would rescale.)"""
    lam, V = np.linalg.eig(L.astype(np.float64))
    R = V @ np.diag(np.exp(lam)) @ V.conj().T
    assert np.abs(R.imag).max() < 1e-8
    Ro = R.real
    assert np.abs(Ro @ Ro.T - np.eye(len(L))).max() < 1e-8
    return Ro


def layer_anatomy(Xa, ya, Xb, yb, classes, n_null, seed):
    """Full per-layer profile: centered configs -> R -> generator plane ->
    containment in the axis-pair plane + nulls N-A (permuted-yb) / N-B (Haar)."""
    info = centered_configs(Xa, ya, Xb, yb, classes)
    Ca_c, Cb_c, P, r = info['Ca_c'], info['Cb_c'], info['P'], info['r']
    ap = axis_pair_plane(Ca_c, Cb_c)
    W = ap['W']
    R = procrustes_R(Ca_c, Cb_c)
    L, th, mod_err, anti = log_matrix(R)
    assert mod_err < 1e-8 and anti < 1e-6, (mod_err, anti)
    gp = gen_plane(L)
    cont = containment(gp['U2'], W)
    sp = spectrum(R)
    rnull = r_spectrum_nulls(Ca_c, Cb_c, yb, Xb, classes, P, n_null, seed + 3)
    # ---- nulls ----
    rng = np.random.default_rng(seed)
    NA, NB = [], []
    for _ in range(n_null):
        yp = rng.permutation(yb)
        Cb2 = centroids(Xb, yp, classes) @ P.T
        Cb2 = Cb2 - Cb2.mean(axis=0, keepdims=True)
        R2 = procrustes_R(Ca_c, Cb2)
        L2, _, me2, an2 = log_matrix(R2)
        assert me2 < 1e-8 and an2 < 1e-6
        NA.append(containment(gen_plane(L2)['U2'], W))
        Q = np.linalg.qr(rng.normal(size=(r, 2)))[0]
        NB.append(containment(Q, W))
    return dict(r=r, uv_angle=ap['uv_angle'], axis_share=ap['axis_share'],
                containment=round(cont, 4), top2_share=gp['top2_share'],
                spectrum=dict(c1=sp['c1'],
                              c2=round(sp['theta'][1] ** 2 * 2 / sp['E'], 4) if sp['E'] > 1e-12 else 0.0,
                              theta_max=sp['theta_max'], E=sp['E']),
                r_null=rnull,
                na=dict(p95=round(float(np.percentile(NA, 95)), 4), mean=round(float(np.mean(NA)), 4), n=n_null),
                nb=dict(p95=round(float(np.percentile(NB, 95)), 4), mean=round(float(np.mean(NB)), 4), n=n_null),
                _P=P, _U2=gp['U2'], _Ca_c=Ca_c, _Cb_c=Cb_c, _Xb=Xb, _yb=yb)


def cross_layer(res20, res39, classes, n_null, seed):
    """Native-space overlap of the L20 and L39 principal rotation planes,
    with nulls N-C (permuted-yb planes per layer) and N-D (Haar in native d)."""
    A20 = res20['_P'].T @ res20['_U2']
    A39 = res39['_P'].T @ res39['_U2']
    real = plane_overlap(A20, A39)
    rng = np.random.default_rng(seed)
    NC = []
    for _ in range(n_null):
        ps = []
        for ln_res in (res20, res39):
            P, Xb, y_ = ln_res['_P'], ln_res['_Xb'], ln_res['_yb']
            yp = rng.permutation(y_)
            Cb2 = centroids(Xb, yp, classes) @ P.T
            Cb2 = Cb2 - Cb2.mean(axis=0, keepdims=True)
            R2 = procrustes_R(ln_res['_Ca_c'], Cb2)
            L2, _, me2, an2 = log_matrix(R2)
            assert me2 < 1e-8 and an2 < 1e-6
            ps.append(P.T @ gen_plane(L2)['U2'])
        NC.append(plane_overlap(ps[0], ps[1]))
    d = A39.shape[0]
    ND = []
    for _ in range(n_null):
        Qa = np.linalg.qr(rng.normal(size=(d, 2)))[0]
        Qb = np.linalg.qr(rng.normal(size=(d, 2)))[0]
        ND.append(plane_overlap(Qa, Qb))
    return dict(real=round(real, 4),
                nc=dict(p95=round(float(np.percentile(NC, 95)), 4), mean=round(float(np.mean(NC)), 4), n=n_null),
                nd=dict(p95=round(float(np.percentile(ND, 95)), 6), mean=round(float(np.mean(ND)), 6), n=n_null))


def gate(res):
    thr = max(res['na']['p95'], res['nb']['p95'])
    passed = res['containment'] > thr
    margin = (res['containment'] - thr) / thr if thr > 0 else 0.0
    return passed, round(float(thr), 4), round(float(margin), 4)


def verdict_from(g39, g20):
    if g39[0] and g20[0]:
        return 'PLANE-AXIS-LOCKED'
    if g39[0] and not g20[0]:
        return 'PLANE-AXIS-L39-ONLY'
    if (not g39[0]) and g20[0]:
        return 'MIXED'
    return 'PLANE-FREE'


def report(vname, g39, g20, xl):
    base = {'PLANE-AXIS-LOCKED':
            'PLANE-AXIS-LOCKED（E1）：两层 containment 均超零分布——R 的主旋转平面与两臂色轴平面重合，'
            '跨臂坐标架差异=色轴平面内的旋转（中层保守顺序被平面内旋转重映射）。',
            'PLANE-AXIS-L39-ONLY':
            'PLANE-AXIS-L39-ONLY（E1）：仅发射层 containment 超门——轴平面锁定是发射层特异，中层旋转自由。',
            'PLANE-FREE':
            'PLANE-FREE（E1）：两层 containment 均不超门——R 的旋转能量与色轴平面无特异耦合，'
            '坐标架旋转是构型级全局自由度。',
            'MIXED': 'MIXED（D16）：仅中层超门、发射层不超——与 P3e/f 中层保守图像冲突，剖面如实并列。'}[vname]
    gate_tag = lambda g: ('超门' if g[0] else '未超门') + (f"(margin {g[2]:.2f}, 门缘)" if g[0] and abs(g[2]) < 0.05 else '')
    xl_tag = '跨层平面稳定' if xl['real'] > xl['nc']['p95'] else '跨层平面不稳定'
    return base + f" L39 {gate_tag(g39)} / L20 {gate_tag(g20)}；跨层重叠 {xl['real']} vs perm p95 {xl['nc']['p95']}（{xl_tag}）。"


# ---------- synthetic scenario helpers (selftest) ----------

def synth_configs(rng, dd=64, k=11, sub=10):
    """Axis-dominant configuration living in a fixed `sub`-dim subspace: coords
    along e1 + small isotropic noise in the remaining subspace dims. Sample
    noise must also stay inside the subspace so the joint centered rank stays
    well-determined (<= 10) — see the underdetermination note in the docstring."""
    Qs = np.linalg.qr(rng.normal(size=(dd, dd)))[0]
    S = Qs[:, :sub]
    e1 = S[:, 0]
    coords = rng.normal(0, 1.0, (k, 1))
    noise = rng.normal(0, 0.25, (k, sub - 1))
    base = coords * e1[None, :] + noise @ S[:, 1:].T
    return base, S


def samples(base, rng, ns, S):
    n = rng.normal(0, .05, (len(base), ns, S.shape[1])) @ S.T
    X = base[:, None, :] + n
    return X.reshape(-1, base.shape[1])


def planar_Q(S, i, j, ang, dd):
    ei, ej = S[:, i], S[:, j]
    return (np.eye(dd) - np.outer(ei, ei) - np.outer(ej, ej)
            + np.outer(ei, np.cos(ang) * ei + np.sin(ang) * ej)
            + np.outer(ej, -np.sin(ang) * ei + np.cos(ang) * ej))


def selftest():
    rng = np.random.default_rng(21)
    k, dd, ns = 11, 64, 12
    classes = list(range(k))
    ya = np.repeat(np.arange(k), ns)
    base, S = synth_configs(rng, dd, k)
    Xa = samples(base, rng, ns, S)
    ang = 0.7
    # 1) rotation IN the axis plane -> containment ~1, c1 ~1, PLANE-AXIS-LOCKED
    Qp = planar_Q(S, 0, 1, ang, dd)
    Xb = samples(base @ Qp.T, rng, ns, S)
    res = layer_anatomy(Xa, ya, Xb, ya.copy(), classes, 20, 5)
    g = gate(res)
    assert res['r'] <= 10, res['r']
    assert res['containment'] > 0.9, res['containment']
    assert res['spectrum']['c1'] > 0.9, res['spectrum']
    assert g[0]
    assert verdict_from(g, g) == 'PLANE-AXIS-LOCKED'
    print(f"SELFTEST-1 axis-plane lock ok (r={res['r']}, cont={res['containment']}, c1={res['spectrum']['c1']}, uv={res['uv_angle']})")
    # 2) rotation orthogonal to the axis -> axis-pair collinear (W=1D), PLANE-FREE
    Qo = planar_Q(S, 2, 3, ang, dd)
    Xb2 = samples(base @ Qo.T, rng, ns, S)
    res_o = layer_anatomy(Xa, ya, Xb2, ya.copy(), classes, 20, 6)
    go = gate(res_o)
    assert res_o['containment'] < res_o['nb']['p95'], (res_o['containment'], res_o['nb'])
    assert verdict_from(go, go) == 'PLANE-FREE'
    print(f"SELFTEST-2 orthogonal plane ok (cont={res_o['containment']} vs nb p95={res_o['nb']['p95']}, uv={res_o['uv_angle']})")
    # 3) Haar diffuse generator (exp of random skew inside the subspace) -> gates fail
    A = rng.normal(size=(S.shape[1], S.shape[1]))
    R10 = exp_skew((A - A.T) / 2.0 * 0.5)
    R_h = S @ R10 @ S.T
    Xb3 = samples(base @ R_h.T, rng, ns, S)
    res_h = layer_anatomy(Xa, ya, Xb3, ya.copy(), classes, 20, 7)
    gh = gate(res_h)
    assert res_h['spectrum']['c1'] < 0.85, res_h['spectrum']  # diffuse: no dominant plane (single Haar draw has heavy variance)
    assert not gh[0]
    assert verdict_from(gh, gh) == 'PLANE-FREE'
    print(f"SELFTEST-3 Haar diffuse ok (c1={res_h['spectrum']['c1']}, cont={res_h['containment']})")
    # 4) plane overlap machine: same plane -> ~1; independent planes -> ~0
    A1 = np.linalg.qr(rng.normal(size=(32, 2)))[0]
    assert plane_overlap(A1, A1) > 0.999
    A2 = np.linalg.qr(rng.normal(size=(32, 2)))[0]
    ov = plane_overlap(A1, A2)
    assert ov < 0.5, ov
    print(f"SELFTEST-4 plane overlap machine ok (same=1.0, independent={ov:.4f})")
    # 5) verdict/report laziness
    for args in [(g, g), (go, go), (g, go), (go, g)]:
        assert isinstance(report(verdict_from(*args), args[0], args[1],
                                 dict(real=.1, nc=dict(p95=.05), nd=dict(p95=.0))), str)
    print('P3H-SELFTEST-OK')


def main(smoke=False):
    n_null = SMOKE_NULL if smoke else N_NULL
    d = np.load(NPZ, allow_pickle=False)
    classes = list(COLORS)
    ya = d['ta_base'].astype(str)
    yb = d['ta_conflict'].astype(str)
    res = {}
    for ln, (ka, kb) in (('L39', ('H_base_L39', 'H_conflict_L39')),
                         ('L20', ('H_base_L20', 'H_conflict_L20'))):
        res[ln] = layer_anatomy(d[ka], ya, d[kb], yb, classes, n_null, SEED + (0 if ln == 'L39' else 1))
        print(f"{ln}: cont={res[ln]['containment']} (NA p95={res[ln]['na']['p95']}, NB p95={res[ln]['nb']['p95']}) "
              f"c1={res[ln]['spectrum']['c1']} (c1_p95={res[ln]['r_null']['c1_p95']}) "
              f"top2={res[ln]['top2_share']} uv={res[ln]['uv_angle']} share={res[ln]['axis_share']} r={res[ln]['r']}", flush=True)
    xl = cross_layer(res['L20'], res['L39'], classes, n_null, SEED + 2)
    print(f"CROSS-LAYER: real={xl['real']} (NC p95={xl['nc']['p95']}, ND p95={xl['nd']['p95']})", flush=True)
    g39, g20 = gate(res['L39']), gate(res['L20'])
    vname = verdict_from(g39, g20)
    vmsg = report(vname, g39, g20, xl)
    detail = {ln: {k2: v2 for k2, v2 in res[ln].items() if not k2.startswith('_')} for ln in res}
    detail['cross_layer'] = xl
    eclass = {'PLANE-AXIS-LOCKED': 'E1', 'PLANE-AXIS-L39-ONLY': 'E1',
              'PLANE-FREE': 'E1', 'MIXED': 'D16'}[vname]
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke, detail=detail,
               prereg='COLOUR_P3H_GLM9_RPLANE_PREREG_v1.md',
               upstream='P3g (3848) FRAME-IDENTIFIABLE; P3e (3846) axis pair; P3f (3847) mid-layer order conservation',
               next_step='锁定→R=色轴平面旋转并入齿轮模型；自由→高秩材料（任务③）检验构型级自由度')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3H-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3h done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
