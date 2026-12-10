# -*- coding: utf-8 -*-
"""P3k (3853): item-level rotation plane retest on the P3i high-rank material.

Prereg: research/glm5/docs/COLOUR_P3K_GLM9_RPLANE_ITEM_PREREG_v1.md
- Object: item-paired Procrustes R between ask arms (color vs combined), 66 items
  per arm, arm-centred, joint subspace r<=65. Constraints ~65-dim (vs 10-dim at
  the centroid level of P3h) — the high-rank retest of PLANE-FREE.
- M1 (primary): c1 of the log R spectrum vs permuted-pairing nulls at L20/L39.
- M2 (descriptive): containment of the colour-axis plane in R's top plane.
- M3 (descriptive): cross-layer top-2 plane overlap vs Haar-in-subspace.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'tests' / 'gpt5')]

from unaided_colour_p3c_glm9_procrustes import procrustes_R  # noqa: E402
from unaided_colour_p3d_glm9_rotstruct import spectrum  # noqa: E402

RES = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3k_glm9_rplane_item'
ARMS = ('color', 'combined')               # frozen primary arm pair
GATE_BLOCKS = (20, 39)
N_PERM = 200
N_HAAR = 100
SEED = 38530


# ---------- pure machinery ----------

def exp_skew(L):
    """exp of a real skew matrix (P3h fixed version: exp(lam), NOT exp(1j*lam))."""
    lam, V = np.linalg.eig(L.astype(np.float64))
    R = V @ np.diag(np.exp(lam)) @ V.conj().T
    assert np.abs(R.imag).max() < 1e-8
    return R.real


def arm_rows(rows, ask):
    """Rows of one ask sorted by item_id (paired across arms by construction)."""
    sel = sorted((r for r in rows if r['ask'] == ask), key=lambda r: r['item_id'])
    return sel


def centered(X):
    X = np.asarray(X, dtype=np.float64)
    return X - X.mean(axis=0, keepdims=True)


def joint_subspace(Xa_c, Xb_c):
    """P3c convention: P = Vt[:r] (r, d); row coords = X @ P.T (x . v_j)."""
    _, sc, Vt = np.linalg.svd(np.concatenate([Xa_c, Xb_c], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    return Vt[:r].copy(), r          # P: (r, d) row-orthonormal


def axis_pair(Ca_c, Cb_c):
    """P3e top singular pair (u, v) of the centred cross-cov Ca_c^T Cb_c,
    computed cheaply through the (k,k) representation. Returns native vectors."""
    Ua, sa, Vat = np.linalg.svd(Ca_c, full_matrices=False)
    Ub, sb, Vbt = np.linalg.svd(Cb_c, full_matrices=False)
    B = np.diag(sa) @ Ua.T @ Ub @ np.diag(sb)
    W, S, Zt = np.linalg.svd(B)
    u = Vat.T @ W[:, 0]
    v = Vbt.T @ Zt[0]
    return u, v, float(S[0])


def orthonormalize(cols):
    Q, _ = np.linalg.qr(np.column_stack(cols))
    return Q


def top_plane(L_sub, P, k=1):
    """Top-k rotation planes of real skew L_sub expressed in native space.
    Eigenvalues of a real skew matrix are pure imaginary +-i*theta, so the
    angle is |Im(lam)| — arctan2 would return +-pi/2 for all of them."""
    lam, V = np.linalg.eig(L_sub)
    assert np.abs(lam.real).max() < 1e-8, np.abs(lam.real).max()
    th = np.abs(lam.imag)
    order = np.argsort(th)[::-1]
    planes = []
    for idx in order[:k]:
        z = V[:, idx]
        re, im = z.real, z.imag
        nr, ni = np.linalg.norm(re), np.linalg.norm(im)
        if nr < 1e-12 or ni < 1e-12:       # theta ~ 0 or pi: degenerate pair
            continue
        planes.append(P @ np.column_stack([re / nr, im / ni]))
    return planes


def containment(plane, Q_axis):
    """Frobenius containment of the 2-dim axis plane in `plane`, normalised by 2."""
    return float(np.linalg.norm(plane.T @ Q_axis, 'fro') ** 2 / 2.0)


def plane_overlap(Pa, Pb):
    k = min(Pa.shape[1], Pb.shape[1])
    return float(np.linalg.norm(Pa.T @ Pb, 'fro') ** 2 / k) if k else 0.0


def verdict_from(spec_real, null_c1, null_E):
    c1, E = spec_real['c1'], spec_real['E']
    th_max = spec_real['theta_max']
    p05c, p95c = np.percentile(null_c1, 5), np.percentile(null_c1, 95)
    adj = (c1 - float(np.mean(null_c1))) / max(float(np.std(null_c1, ddof=1)), 1e-12)
    if th_max < 0.01:                   # absolute near-identity (prereg v1.2)
        return 'R-TRIVIAL', adj
    if c1 > p95c and adj >= 3.0:
        return 'PLANE-LOCKED', adj
    if p05c <= c1 <= p95c:
        return 'PLANE-FREE-CONFIRMED', adj
    return 'PLANE-INTERMEDIATE', adj


# ---------- layer analysis ----------

def pair_rotation(Xa_c, Xb_c, rng, n_perm):
    """Determined-subspace item-paired Procrustes (prereg v1.1).
    Returns (Mq native map, q, R, spec, null_c1, null_E)."""
    P, r = joint_subspace(Xa_c, Xb_c)
    A, B = Xa_c @ P.T, Xb_c @ P.T
    sv = np.linalg.svd(A, compute_uv=False)
    q = int((sv > sv.max() * 1e-10).sum())
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Qa = Vt[:q].T
    A_det, B_det = A @ Qa, B @ Qa
    R = procrustes_R(A_det, B_det)
    spec = spectrum(R)
    nc1, nE = [], []
    for _ in range(n_perm):
        sn = spectrum(procrustes_R(A_det, B_det[rng.permutation(B_det.shape[0])]))
        nc1.append(sn['c1'])
        nE.append(sn['E'])
    # Qa-coords -> native column map: x_col = P.T @ Qa @ d
    return P.T @ Qa, q, R, spec, np.array(nc1), np.array(nE)


def layer_analysis(H, rows, rng):
    Xa = H[[rows.index(r) for r in arm_rows(rows, ARMS[0])]]
    Xb = H[[rows.index(r) for r in arm_rows(rows, ARMS[1])]]
    # pairing integrity: item_id sequences identical (selftest covers order)
    Xa_c, Xb_c = centered(Xa), centered(Xb)
    Mq, q, R, spec, nc1, nE = pair_rotation(Xa_c, Xb_c, rng, N_PERM)
    # colour-axis plane + containment in top plane
    ya = np.array([ATTR_COLOR.index(rr['color']) for rr in arm_rows(rows, ARMS[0])])
    yb = np.array([ATTR_COLOR.index(rr['color']) for rr in arm_rows(rows, ARMS[1])])
    Ca_c, Cb_c = config_cent(Xa, ya), config_cent(Xb, yb)
    u, v, _ = axis_pair(Ca_c, Cb_c)
    Q_axis = orthonormalize([u, v])
    L, _, mod_err, anti = log_matrix(R)
    planes = top_plane(L, Mq, k=2)
    cont1 = containment(planes[0], Q_axis) if planes else None
    # null containment
    cont_null = []
    for _ in range(min(N_PERM, 50)):
        perm = rng.permutation(Xb_c.shape[0])
        _, _, Rn, _, _, _ = pair_rotation(Xa_c, centered(Xb)[perm], rng, 0)
        Ln, _, _, _ = log_matrix(Rn)
        pl = top_plane(Ln, Mq, k=1)
        if pl:
            cont_null.append(containment(pl[0], Q_axis))
    return dict(Mq=Mq, q=q, spec=spec, null_c1=nc1, null_E=nE,
                Q_axis=Q_axis, planes=planes, cont1=cont1,
                cont_null=np.array(cont_null) if cont_null else None,
                mod_err=mod_err, anti=anti)


def config_cent(X, y):
    k = int(y.max()) + 1
    C = np.stack([X[y == j].mean(axis=0) for j in range(k)])
    return C - C.mean(axis=0, keepdims=True)


def log_matrix(R):
    """Real antisymmetric log (P3d port)."""
    lam, V = np.linalg.eig(R.astype(np.float64))
    th_signed = np.arctan2(lam.imag, lam.real)
    Lc = V @ np.diag(1j * th_signed) @ V.conj().T
    L = Lc.real
    return L, np.abs(th_signed), float(np.abs(np.abs(lam) - 1).max()), \
        float(np.abs(L + L.T).max())


# ---------- synthetic selftest scenarios ----------

def synth_items(seed, mode, dd=128, n=66):
    """Xa rows live in a shared 65-dim subspace S (centred rank 65 in dd=128);
    'locked' rotates inside a plane P0 that lies within S."""
    rng = np.random.default_rng(seed)
    S = np.linalg.qr(rng.normal(size=(dd, dd - 1)))[0]        # (dd, 127) col-orth
    base = rng.normal(0, 1.0, (n, dd - 1)) @ S.T              # rows in span(S)
    if mode == 'locked':
        # base span must CONTAIN the rotation plane P0, otherwise the
        # determined-subspace restriction only sees P0's projection
        P0 = np.linalg.qr(rng.normal(size=(dd - 1, 2)))[0]    # plane inside S
        P0f = S @ P0                                          # (dd, 2) native
        S63 = S[:, :dd - 65]                                  # 63-dim complement
        w = rng.normal(0, 1.0, (n, dd - 65)) @ S63.T
        c = rng.normal(0, 1.0, n)
        d = rng.normal(0, 1.0, n)
        base = w + c[:, None] * P0f[:, 0][None, :] + d[:, None] * P0f[:, 1][None, :]
        th = 0.3
        # exact rotation in the P0f plane: R0 = I + (cos-1)(p0p0^T + p1p1^T)
        #                                        + sin(p1p0^T - p0p1^T)
        R0 = np.eye(dd)
        R0 += (np.cos(th) - 1) * (np.outer(P0f[:, 0], P0f[:, 0])
                                  + np.outer(P0f[:, 1], P0f[:, 1]))
        R0 += np.sin(th) * (np.outer(P0f[:, 1], P0f[:, 0])
                            - np.outer(P0f[:, 0], P0f[:, 1]))
        Xb = base @ R0 + rng.normal(0, 0.01, (n, dd))
        return base, Xb, P0f
    if mode == 'diffuse':
        # null-isomorphic: broken pairing + noise (a generic item-permutation
        # transform — genuinely high-dim; a calibrated gate must NOT call it
        # PLANE-LOCKED)
        perm = rng.permutation(n)
        Xb = base[perm] + rng.normal(0, 0.01, (n, dd))
        return base, Xb, None
    if mode == 'trivial':
        return base, base.copy(), None
    raise ValueError(mode)


def selftest():
    rngN = np.random.default_rng(11)

    # 1) locked: single-plane rotation inside S -> PLANE-LOCKED, plane contained
    Xa, Xb, P0 = synth_items(1, 'locked')
    Mq, q, R, spec, nc1, nE = pair_rotation(centered(Xa), centered(Xb), rngN, 50)
    v, adj = verdict_from(spec, nc1, nE)
    assert v == 'PLANE-LOCKED', (v, spec, adj)
    L, _, me, anti = log_matrix(R)
    assert me < 1e-6 and anti < 1e-8, (me, anti)
    pl = top_plane(L, Mq, k=1)[0]
    assert containment(pl, P0) > 0.8, containment(pl, P0)  # top plane ~= P0

    # 2) diffuse: isotropic rotation -> not PLANE-LOCKED
    Xa, Xb, _ = synth_items(2, 'diffuse')
    Mq, q, R, spec, nc1, nE = pair_rotation(centered(Xa), centered(Xb), rngN, 50)
    v, adj = verdict_from(spec, nc1, nE)
    assert v in ('PLANE-FREE-CONFIRMED', 'PLANE-INTERMEDIATE'), (v, spec['c1'], adj)

    # 3) trivial: Xb = Xa -> R-TRIVIAL
    Xa, Xb, _ = synth_items(3, 'trivial')
    Mq, q, R, spec, nc1, nE = pair_rotation(centered(Xa), centered(Xb), rngN, 50)
    v, adj = verdict_from(spec, nc1, nE)
    assert v == 'R-TRIVIAL', (v, spec['E'])

    # 4) axis_pair machinery: M v = sigma u identity on random configs
    rng = np.random.default_rng(4)
    Ca = rng.normal(size=(11, 64))
    Cb = rng.normal(size=(11, 64))
    Ca -= Ca.mean(0, keepdims=True)
    Cb -= Cb.mean(0, keepdims=True)
    u, vv, s0 = axis_pair(Ca, Cb)
    M = Ca.T @ Cb
    assert np.abs(M @ vv - s0 * u).max() < 1e-8
    U2, S2, Vt2 = np.linalg.svd(M)
    assert abs(abs(float(u @ U2[:, 0])) - 1) < 1e-8 and abs(abs(float(vv @ Vt2[0])) - 1) < 1e-8

    # 5) pairing/oracle: arm_rows sorted by item_id is deterministic
    rows = [{'item_id': f'i{i}', 'ask': 'color'} for i in (3, 1, 2)]
    assert [r['item_id'] for r in arm_rows(rows, 'color')] == ['i1', 'i2', 'i3']
    print('SELFTEST 5/5 PASSED', flush=True)


# ---------- main ----------

def main(n_perm=None):
    if n_perm is not None:
        global N_PERM
        N_PERM = n_perm
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(RES / 'meta.jsonl', encoding='utf-8')]
    assert len(rows) == 264
    data = np.load(RES / 'activations.npz', allow_pickle=False)

    results = {}
    layer_store = {}
    for b in GATE_BLOCKS:
        H = data[f'H_L{b + 1}']
        rng = np.random.default_rng(SEED + b)
        res = layer_analysis(H, rows, rng)
        verdict, adj = verdict_from(res['spec'], res['null_c1'], res['null_E'])
        entry = {
            'q': res['q'], 'spec': res['spec'],
            'null_c1_mean': round(float(res['null_c1'].mean()), 4),
            'null_c1_sd': round(float(res['null_c1'].std(ddof=1)), 4),
            'null_c1_p95': round(float(np.percentile(res['null_c1'], 95)), 4),
            'null_E_p05': round(float(np.percentile(res['null_E'], 5)), 4),
            'c1_adj': round(adj, 2), 'verdict': verdict,
            'cont1': res['cont1'],
            'cont1_null_mean': (round(float(res['cont_null'].mean()), 4)
                                if res['cont_null'] is not None else None),
            'mod_err': res['mod_err'], 'anti_err': res['anti'],
        }
        results[f'L{b}'] = entry
        layer_store[b] = res
        print(f"L{b}: verdict={verdict} c1={spec_str(res['spec'])} adj={adj:.1f} "
              f"q={res['q']} E={res['spec']['E']} null_c1={entry['null_c1_mean']}"
              f"+-{entry['null_c1_sd']} cont1={entry['cont1']} "
              f"(null {entry['cont1_null_mean']})", flush=True)

    # M3: cross-layer top-2 plane overlap (native space)
    p20 = np.column_stack(layer_store[20]['planes'][:2]) if len(layer_store[20]['planes']) >= 2 else None
    p39 = np.column_stack(layer_store[39]['planes'][:2]) if len(layer_store[39]['planes']) >= 2 else None
    if p20 is not None and p39 is not None:
        ov = plane_overlap(p20, p39)
        rng = np.random.default_rng(SEED + 999)
        haar = []
        for _ in range(N_HAAR):
            A = np.linalg.qr(rng.normal(size=(p20.shape[0], p20.shape[1])))[0]
            Bq = np.linalg.qr(rng.normal(size=(p39.shape[0], p39.shape[1])))[0]
            haar.append(plane_overlap(A, Bq))
        m3 = {'overlap': round(ov, 6),
              'haar_mean': round(float(np.mean(haar)), 6),
              'haar_p95': round(float(np.percentile(haar, 95)), 6)}
        print('M3 cross-layer overlap:', m3, flush=True)
    else:
        m3 = None

    vs = [results[f'L{b}']['verdict'] for b in GATE_BLOCKS]
    if 'PLANE-LOCKED' in vs:
        overall = 'PLANE-LOCKED'
    elif all(v == 'R-TRIVIAL' for v in vs):
        overall = 'R-TRIVIAL'
    elif all(v == 'PLANE-FREE-CONFIRMED' for v in vs):
        overall = 'PLANE-FREE-CONFIRMED'
    else:
        overall = 'PLANE-INTERMEDIATE'
    msgs = {
        'PLANE-LOCKED': 'PLANE-LOCKED（E1）：item 级条件变换集中于少数主平面——P3h 的 PLANE-FREE 限于质心级，扰动场有低维核。',
        'PLANE-FREE-CONFIRMED': 'PLANE-FREE-CONFIRMED（E1）：高秩 item 级条件下旋转能量仍弥散——P3h 结论保持，扰动场=分布式微小旋转场。',
        'R-TRIVIAL': 'R-TRIVIAL（E1）：配对间旋转能量近零，ask 条件近似平移。',
        'PLANE-INTERMEDIATE': 'PLANE-INTERMEDIATE（D16）：门层判决不一致或处过渡带，剖面如实并列。',
    }
    report = {'verdict': overall, 'e_class': 'E1', 'phase': 3853,
              'prereg': 'COLOUR_P3K_GLM9_RPLANE_ITEM_PREREG_v1.md',
              'layers': results, 'm3_cross_layer': m3, 'msg': msgs[overall]}
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding='utf-8')
    print('VERDICT:', overall, flush=True)
    print(msgs[overall], flush=True)


ATTR_COLOR = ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
              'orange', 'brown', 'pink', 'gray']


def spec_str(spec):
    return f"{spec['c1']:.3f}"


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(n_perm=20)
    else:
        main()
