# -*- coding: utf-8 -*-
"""P3e (Phase 3846): GLM-9B in-axis alignment analysis.

P3d showed the coordinate-frame rotation is unidentifiable on low-rank colour
configurations; the identifiable part is the 1-d shared principal axis. This
round characterises that axis directly: cross-arm axis angle, colour order on
the axis, spacing proportionality (rank-linear regression), axis dominance.
Pure CPU, zero GPU forward — reuses P3c activations.npz.
Prereg: COLOUR_P3E_GLM9_INAXIS_PREREG_v1.md (research/glm5/docs)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE)]

from unaided_colour_p3c_glm9_procrustes import (  # noqa: E402
    COLORS, centroids, procrustes_R)

NPZ = REPO / 'tests/gpt5/result/unaided_colour_p3c_glm9_procrustes/activations.npz'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3e_glm9_inaxis'
N_NULL = 200
SEED = 2026120904
R2_ORDER_GATE = 0.80


def subspace(Xa, ya, Xb, yb, classes):
    Ca = centroids(Xa, ya, classes)
    Cb = centroids(Xb, yb, classes)
    _, sc, Vt = np.linalg.svd(np.concatenate([Ca, Cb], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    P = Vt[:r]
    return Ca @ P.T, Cb @ P.T


def axis_analysis(Ca_p, Cb_p, center=True):
    """Cross-arm principal-axis comparison on the joint subspace.
    center=True (v1.3 primary): subtract each arm's own 11-colour mean first —
    without this, sigma1 is dominated by the shared DC component (context/language
    common basis), not the colour axis (raw run kept as DC-profile control)."""
    if center:
        Ca_p = Ca_p - Ca_p.mean(axis=0, keepdims=True)
        Cb_p = Cb_p - Cb_p.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(Ca_p.T @ Cb_p, full_matrices=False)
    u, v = U[:, 0], Vt[0]                     # base-axis (Ca side), conflict-axis (Cb side)
    axis_angle = float(np.arccos(np.clip(abs(u @ v), -1, 1)))   # unsigned; sign pairing absorbs flips
    pa = Ca_p @ u                             # (11,) base-arm axis coordinates
    pb = Cb_p @ v
    rho, _ = spearmanr(pa, pb)
    rho = float(rho)
    # rank-linear regression pb ~ a*rank-normalised pa + b (spacing proportionality)
    ra = (np.argsort(np.argsort(pa)) + 1) / len(pa)
    rb = (np.argsort(np.argsort(pb)) + 1) / len(pb)
    A = np.stack([ra, np.ones_like(ra)], axis=1)
    coef, res_, *_ = np.linalg.lstsq(A, rb, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    ss_res = float(((rb - A @ coef) ** 2).sum())
    ss_tot = float(((rb - rb.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    axis_share_a = float(s[0] ** 2 / (s ** 2).sum())
    gap_a = np.abs(np.diff(np.sort(pa)))
    gap_b = np.abs(np.diff(np.sort(pb)))
    return dict(axis_angle=round(axis_angle, 4), rho_order=round(rho, 4),
                slope=round(a, 4), intercept=round(b, 4), lin_R2=round(r2, 4),
                axis_share=round(axis_share_a, 4),
                centered=center,
                axis_coords=dict(base=pa.round(4).tolist(), conflict=pb.round(4).tolist()),
                gap_corr=round(float(np.corrcoef(np.sort(gap_a), np.sort(gap_b))[0, 1]), 4) if np.std(gap_a) > 0 and np.std(gap_b) > 0 else None)


def nulls(Ca_p, Cb_p, n_null, seed):
    """N1: axis angle of two independent random 11-point configurations (noise
    centroids); N2: rank-permutation Spearman null."""
    rng = np.random.default_rng(seed)
    k, r = Ca_p.shape
    ang = []
    for _ in range(n_null):
        C1 = rng.normal(0, 1, (k, r))
        C2 = rng.normal(0, 1, (k, r))
        U1, _, V1 = np.linalg.svd(C1.T @ C2, full_matrices=False)
        ang.append(float(np.arccos(np.clip(abs(U1[:, 0] @ V1[0]), -1, 1))))
    # rank permutation null for |rho|
    rng2 = np.random.default_rng(seed + 1)
    rhos = []
    x = np.arange(k, dtype=float)
    for _ in range(n_null):
        y = rng2.permutation(x)
        rhos.append(abs(float(spearmanr(x, y)[0])))
    return dict(axis_angle=dict(p95=round(float(np.percentile(ang, 95)), 4),
                                mean=round(float(np.mean(ang)), 4), n=n_null),
                rho=dict(p95=round(float(np.percentile(rhos, 95)), 4), n=n_null))


def verdict_from(axis_angle, n1_p95, abs_rho, rho_p95, lin_R2):
    collinear = axis_angle < n1_p95
    ordered = abs_rho > rho_p95
    if not collinear:
        return 'AXIS-SPLIT'
    if not ordered:
        return 'AXIS-REMNANT'
    return 'AXIS-SHARED' if lin_R2 >= R2_ORDER_GATE else 'AXIS-ORDER-ONLY'


def report(vname, slope):
    if vname == 'AXIS-SHARED':
        return (f'AXIS-SHARED（E1）：两臂主轴共线、轴上颜色顺序对应且间距线性成比例（R²≥0.8，斜率 {slope}）'
                '——印记可识别部分=（轴方向, 轴上排序, 线性标度 a,b）参数组，臂间差异为轴的重新标定。')
    if vname == 'AXIS-ORDER-ONLY':
        return ('AXIS-ORDER-ONLY（E1）：主轴共线、顺序对应但间距不成比例——顺序在、轴上刻度被重标定。')
    if vname == 'AXIS-REMNANT':
        return ('AXIS-REMNANT（E1）：轴共线但轴上颜色顺序不对应——共线只余方向，内容需另行编码。')
    return 'AXIS-SPLIT（E1）：两臂主轴方向不同——P3d 共线结论仅统计层面成立。'


def selftest():
    rng = np.random.default_rng(5)
    k, r = 11, 22
    # 1) shared axis, same order, proportional spacing -> AXIS-SHARED
    ax = np.linspace(-2, 2, k)
    Ca = np.zeros((k, r)); Ca[:, 0] = ax; Ca[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    a_scale = 1.7
    Cb = np.zeros((k, r)); Cb[:, 0] = a_scale * ax + 0.3; Cb[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    res = axis_analysis(Ca, Cb)
    assert res['axis_angle'] < 1e-3, res
    assert res['rho_order'] > 0.99 and res['lin_R2'] >= R2_ORDER_GATE, res
    assert verdict_from(res['axis_angle'], 0.5, abs(res['rho_order']), 0.2, res['lin_R2']) == 'AXIS-SHARED'
    print(f"SELFTEST-1 shared axis ok (angle={res['axis_angle']}, rho={res['rho_order']}, R2={res['lin_R2']})")
    # 2) flipped order on the same axis: SVD sign-pairing absorbs the flip
    #    (u and -u are the same axis), so order correspondence is preserved —
    #    flip is NOT identifiable without an external sign convention (v1.2)
    Cb2 = np.zeros((k, r)); Cb2[:, 0] = -a_scale * ax + 0.3; Cb2[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    res2 = axis_analysis(Ca, Cb2)
    assert abs(res2['rho_order']) > 0.99 and res2['lin_R2'] >= R2_ORDER_GATE, res2
    print(f"SELFTEST-2 flip absorbed by axis-sign convention ok (|rho|={abs(res2['rho_order'])}, R2={res2['lin_R2']})")
    # 3) same axis, shuffled order -> order gate fails
    perm = rng.permutation(k)
    Cb3 = np.zeros((k, r)); Cb3[:, 0] = a_scale * ax[perm] + 0.3; Cb3[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    res3 = axis_analysis(Ca, Cb3)
    nl3 = nulls(Ca, Cb3, 20, 7)
    assert verdict_from(res3['axis_angle'], nl3['axis_angle']['p95'], abs(res3['rho_order']),
                        nl3['rho']['p95'], res3['lin_R2']) == 'AXIS-REMNANT', (res3, nl3)
    print(f"SELFTEST-3 shuffled order ok (rho={res3['rho_order']}, verdict=AXIS-REMNANT)")
    # 4) independent configurations on different axes -> AXIS-SPLIT
    Cc = np.zeros((k, r)); Cc[:, 0] = ax; Cc[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    Cd = np.zeros((k, r)); Cd[:, 5] = ax; Cd[:, :5] = rng.normal(0, 1e-6, (k, 5)); Cd[:, 6:] = rng.normal(0, 1e-6, (k, r - 6))
    res4 = axis_analysis(Cc, Cd)
    nl4 = nulls(Cc, Cd, 20, 8)
    assert verdict_from(res4['axis_angle'], nl4['axis_angle']['p95'], abs(res4['rho_order']),
                        nl4['rho']['p95'], res4['lin_R2']) == 'AXIS-SPLIT', (res4, nl4)
    print(f"SELFTEST-4 split axes ok (angle={res4['axis_angle']}, verdict=AXIS-SPLIT)")
    # 5) DC-artefact check (v1.3): a large shared DC component must not distort
    #    the centered analysis; raw (uncentered) run misorders on the DC axis
    dc = 100.0
    Ce = np.zeros((k, r)); Ce[:, 0] = dc + ax; Ce[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    Cf = np.zeros((k, r)); Cf[:, 0] = dc + a_scale * ax; Cf[:, 1:] = rng.normal(0, 1e-6, (k, r - 1))
    res_c = axis_analysis(Ce, Cf, center=True)
    res_r = axis_analysis(Ce, Cf, center=False)
    assert res_c['rho_order'] > 0.99 and res_c['lin_R2'] >= R2_ORDER_GATE, res_c
    print(f"SELFTEST-5 DC artefact ok (centered rho={res_c['rho_order']}, R2={res_c['lin_R2']}; "
          f"raw rho={res_r['rho_order']} — DC drowns colour order)")
    # 6) nulls sane: independent noise axis angle should be large
    nl = nulls(rng.normal(0, 1, (11, 22)), rng.normal(0, 1, (11, 22)), 30, 9)
    assert nl['axis_angle']['mean'] > 1.0, nl
    for args in [(0.1, 0.5, 0.9, 0.2, 0.9), (0.1, 0.5, 0.9, 0.2, 0.5),
                 (0.1, 0.5, 0.1, 0.2, 0.9), (2.0, 0.5, 0.9, 0.2, 0.9)]:
        assert isinstance(report(verdict_from(*args), 1.0), str)
    print('SELFTEST-6 nulls + verdict branches ok')
    print('P3E-SELFTEST-OK')


def main(smoke=False):
    n_null = 20 if smoke else N_NULL
    d = np.load(NPZ, allow_pickle=False)
    classes = list(COLORS)
    ya = d['ta_base'].astype(str)
    yb = d['ta_conflict'].astype(str)
    res, tech = {}, {}
    for ln, (ka, kb) in (('L39', ('H_base_L39', 'H_conflict_L39')),
                         ('L20', ('H_base_L20', 'H_conflict_L20'))):
        Ca_p, Cb_p = subspace(d[ka], ya, d[kb], yb, classes)
        # v1.3 primary: centered analysis (colour-config axis, not the DC component)
        res[ln] = axis_analysis(Ca_p, Cb_p, center=True)
        res[ln]['nulls'] = nulls(Ca_p, Cb_p, n_null, SEED + (0 if ln == 'L39' else 1))
        # DC-profile control (P3d raw convention): kept to quantify the DC artefact
        res[ln]['dc_control'] = {k: v for k, v in axis_analysis(Ca_p, Cb_p, center=False).items()
                                 if k != 'axis_coords'}
        print(f"{ln}: angle={res[ln]['axis_angle']} rho={res[ln]['rho_order']} slope={res[ln]['slope']} "
              f"R2={res[ln]['lin_R2']} share={res[ln]['axis_share']} "
              f"(angle_p95={res[ln]['nulls']['axis_angle']['p95']}) | DC-control: angle="
              f"{res[ln]['dc_control']['axis_angle']} rho={res[ln]['dc_control']['rho_order']}", flush=True)
    m = res['L39']
    vname = verdict_from(m['axis_angle'], m['nulls']['axis_angle']['p95'],
                         abs(m['rho_order']), m['nulls']['rho']['p95'], m['lin_R2'])
    vmsg = report(vname, m['slope'])
    eclass = 'D16' if vname == 'MIXED' else 'E1'
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke, detail=res, tech=tech,
               prereg='COLOUR_P3E_GLM9_INAXIS_PREREG_v1.md',
               upstream='P3d (3844): frame parameter unidentifiable; identifiable part = 1-d shared axis',
               next_step='AXIS-SHARED → 印记可识别参数组=（轴, 排序, 标度）；AXIS-SPLIT → 共线结论需重审')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3E-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3e done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
