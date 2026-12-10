# -*- coding: utf-8 -*-
"""P3g (Phase 3848): centered-configuration frame identifiability + high-rank material design.

P3e's DC correction invalidated the "low-rank" basis of P3d's unidentifiability
verdict: after per-arm centering the colour configuration is mid-rank
(axis_share 0.33-0.57). This round re-runs the P3c dual-endpoint alignment test
and the P3d R-spectrum machinery on CENTERED configurations to decide whether
the coordinate-frame rotation R is identifiable after all.
Zero GPU (P3c npz reuse). High-rank multi-attribute material generator fires
only if the frame stays unidentifiable.
Prereg: COLOUR_P3G_GLM9_FRAMEID_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE)]

from unaided_colour_p3c_glm9_procrustes import (  # noqa: E402
    COLORS, centroids, procrustes_R, ortho_err, nn_centroid_acc)
from unaided_colour_p3d_glm9_rotstruct import spectrum, log_matrix, sem_basis  # noqa: E402

NPZ = REPO / 'tests/gpt5/result/unaided_colour_p3c_glm9_procrustes/activations.npz'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3g_glm9_frameid'
N_NULL = 200
SMOKE_NULL = 20
SEED = 2026120906
SIZES = ('small', 'medium', 'large')
TEXTURES = ('metal', 'wood')


# ---------- centered configuration pipeline ----------

def centered_configs(Xa, ya, Xb, yb, classes):
    """Per-arm centered centroids in the joint (centered) subspace; also return
    the projection P and arm means for sample-level LOO."""
    Ca = centroids(Xa, ya, classes)
    Cb = centroids(Xb, yb, classes)
    Ca_c = Ca - Ca.mean(axis=0, keepdims=True)
    Cb_c = Cb - Cb.mean(axis=0, keepdims=True)
    _, sc, Vt = np.linalg.svd(np.concatenate([Ca_c, Cb_c], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    P = Vt[:r]
    return dict(Ca_c=Ca_c @ P.T, Cb_c=Cb_c @ P.T, P=P, r=r, s=sc, Ca_c_raw=Ca_c, Cb_c_raw=Cb_c)


def rms_of(Ca_c, Cb_c, classes):
    R = procrustes_R(Ca_c, Cb_c)
    return float(np.linalg.norm(Ca_c @ R - Cb_c) / np.sqrt(len(classes))), R


def centered_loo(Xa, ya, P, m_a, Cb_c, classes):
    """Sample-level LOO aligned NN on centered configurations: drop sample i,
    rebuild+recenter train centroids, align to Cb_c, NN of the centered sample."""
    ok = 0
    for i in range(len(ya)):
        m = np.ones(len(ya), dtype=bool); m[i] = False
        Ci = centroids(Xa[m], ya[m], classes) @ P.T
        Ci_c = Ci - Ci.mean(axis=0, keepdims=True)
        Ri = procrustes_R(Ci_c, Cb_c)
        xi = (Xa[i] - m_a) @ P.T
        d2 = ((xi[None, :] @ Ri - Cb_c) ** 2).sum(axis=-1)
        ok += int(classes[int(d2.argmin())] == ya[i])
    return ok / len(ya)


def nulls_centered(Xa, ya, Xb, yb, P, m_a, m_b, Cb_c, classes, n_null, seed):
    """(a) rms null: permute yb -> recenter -> rms; (b) shuf null: LOO alignment
    with row-shuffled train configuration (target = real Cb_c); both centered."""
    rng = np.random.default_rng(seed)
    Ca_c = (centroids(Xa, ya, classes) @ P.T)
    Ca_c = Ca_c - Ca_c.mean(axis=0, keepdims=True)
    rms, shuf = [], []
    for _ in range(n_null):
        yp = rng.permutation(yb)
        Cb2 = centroids(Xb, yp, classes) @ P.T
        Cb2 = Cb2 - Cb2.mean(axis=0, keepdims=True)
        r, _ = rms_of(Ca_c, Cb2, classes)
        rms.append(r)
    rng2 = np.random.default_rng(seed + 1)
    k = len(classes)
    for _ in range(n_null):
        ok = 0
        rp = rng2.permutation(k)
        for i in range(len(ya)):
            m = np.ones(len(ya), dtype=bool); m[i] = False
            Ci = centroids(Xa[m], ya[m], classes) @ P.T
            Ci_c = Ci - Ci.mean(axis=0, keepdims=True)
            Ri = procrustes_R(Ci_c[rp], Cb_c)
            xi = (Xa[i] - m_a) @ P.T
            d2 = ((xi[None, :] @ Ri - Cb_c) ** 2).sum(axis=-1)
            ok += int(classes[int(d2.argmin())] == ya[i])
        shuf.append(ok / len(ya))
    return dict(rms=dict(p95=round(float(np.percentile(rms, 95)), 4), mean=round(float(np.mean(rms)), 4), n=n_null),
                shuf=dict(p95=round(float(np.percentile(shuf, 95)), 4), mean=round(float(np.mean(shuf)), 4), n=n_null))


def r_spectrum_nulls(Ca_c, Cb_c, yb, Xb, classes, P, n_null, seed):
    """N2 permutation-yb R spectrum null on centered configurations."""
    rng = np.random.default_rng(seed)
    c1s, thmaxs = [], []
    for _ in range(n_null):
        yp = rng.permutation(yb)
        Cb2 = centroids(Xb, yp, classes) @ P.T
        Cb2 = Cb2 - Cb2.mean(axis=0, keepdims=True)
        R2 = procrustes_R(Ca_c, Cb2)
        s2 = spectrum(R2)
        c1s.append(s2['c1']); thmaxs.append(s2['theta_max'])
    return dict(c1_p95=round(float(np.percentile(c1s, 95)), 4),
                c1_mean=round(float(np.mean(c1s)), 4),
                theta_max_p95=round(float(np.percentile(thmaxs, 95)), 4), n=n_null)


def run_layer(Xa, ya, Xb, yb, classes, n_null, seed):
    info = centered_configs(Xa, ya, Xb, yb, classes)
    Ca_c, Cb_c, P, r = info['Ca_c'], info['Cb_c'], info['P'], info['r']
    m_a, m_b = Xa.mean(axis=0), Xb.mean(axis=0)
    rms_real, R = rms_of(Ca_c, Cb_c, classes)
    loo_a = centered_loo(Xa, ya, P, m_a, Cb_c, classes)
    loo_b = centered_loo(Xb, yb, P, m_b, Ca_c, classes)
    nl = nulls_centered(Xa, ya, Xb, yb, P, m_a, m_b, Cb_c, classes, n_null, seed)
    sp = spectrum(R)
    L, th, mod_err, anti = log_matrix(R)
    assert mod_err < 1e-8 and anti < 1e-6, (mod_err, anti)
    # centered cross-cov sigma ratio (configuration dimensionality)
    s_cross = np.linalg.svd(Ca_c.T @ Cb_c, compute_uv=False)
    sig_ratio = round(float(s_cross[1] / s_cross[0]), 4)
    rspec = r_spectrum_nulls(Ca_c, Cb_c, yb, Xb, classes, P, n_null, seed + 2)
    return dict(rms_real=round(rms_real, 4), loo=dict(a2b=round(loo_a, 4), b2a=round(loo_b, 4)),
                null=nl, spectrum=dict(c1=sp['c1'], theta_max=sp['theta_max'], E=sp['E']),
                r_null=rspec, sig2_ratio=sig_ratio, subspace_dim=r)


def verdict_from(rms_real, rms_p95, loo, shuf_p95, c1, c1_p95):
    shape_ok = rms_real < rms_p95
    readout_ok = loo['a2b'] > shuf_p95 or loo['b2a'] > shuf_p95
    if not shape_ok and not readout_ok:
        return 'FRAME-NONE'
    if shape_ok and readout_ok and c1 > c1_p95:
        return 'FRAME-IDENTIFIABLE'
    if shape_ok or readout_ok:
        return 'FRAME-ALIGN-ONLY'
    return 'MIXED'


def report(vname):
    if vname == 'FRAME-IDENTIFIABLE':
        return ('FRAME-IDENTIFIABLE（E1）：中心化后双终点显著且 R 谱集中超零分布——坐标架参数可识别，'
                'P3d「不可识别」判决按 DC 伪象部分撤销；印记=（中心化构型, 坐标架 R）双对象。')
    if vname == 'FRAME-ALIGN-ONLY':
        return ('FRAME-ALIGN-ONLY（E1）：中心化后对齐可行但 R 谱仍弥散——跨臂几何可对齐，'
                '坐标架旋转矩阵不可唯一解释；高秩材料必要性确认。')
    if vname == 'FRAME-NONE':
        return ('FRAME-NONE（E1）：中心化后两臂构型无共享形状——跨臂差异为内容级重写，'
                'P3c 对齐增益主要来自 DC 分量。')
    return 'MIXED（D16）：终点不一致，剖面如实并列。'


# ---------- high-rank material generator (conditional) ----------

NOUNS = ['kont', 'fil', 'mip', 'dax', 'lun', 'tep', 'vok', 'sif', 'nad', 'rul', 'gem',
         'hun', 'wex', 'zor', 'kib', 'paf', 'tul', 'cen', 'boq', 'yiv', 'sag', 'mel']


def gen_material():
    """11 colours x 3 sizes x 2 textures x 2 nouns = 132 items; templates ask
    colour/size/texture/combined, embedding multiple orthogonal attributes so
    the item-centroid configuration is high-rank."""
    rng = np.random.default_rng(SEED)
    rows = []
    tpl = {
        'color': 'Question: What is the most typical color of the {noun}? Answer:',
        'size': 'Question: What is the most typical size of the {noun}? Answer:',
        'texture': 'Question: What is the most typical texture of the {noun}? Answer:',
        'combined': 'Question: What are the size, texture and color of the {noun}? Answer:',
    }
    items = []
    for ci, col in enumerate(COLORS):
        for sz in SIZES:
            for tx in TEXTURES:
                noun = NOUNS[(ci * 6 + SIZES.index(sz) * 2 + TEXTURES.index(tx)) % len(NOUNS)]
                items.append(dict(color=col, size=sz, texture=tx, noun=noun,
                                  item_id=f'{col}-{sz}-{tx}-{noun}'))
    seen = set()
    for it in items:
        for qname, tmpl in tpl.items():
            ids = rng.permutation(len(items))[:0]  # placeholder to keep rng stable
            rows.append(dict(item_id=it['item_id'], question=tpl[qname].format(noun=it['noun']),
                             ask=qname, color=it['color'], size=it['size'],
                             texture=it['texture'], noun=it['noun']))
            seen.add(it['item_id'])
    assert len(items) == 66 and len(seen) == 66
    assert len(rows) == 66 * 4
    assert all(r['noun'] in NOUNS for r in rows)
    return rows


def selftest():
    rng = np.random.default_rng(11)
    k, dd = 11, 64
    # 1) synthetic mid-rank CONCENTRATED rotation (one planar pair) -> dual
    #    endpoints + concentrated c1. (A Haar-embedded diffuse rotation must NOT
    #    reach FRAME-IDENTIFIABLE — see SELFTEST-1b.)
    base = rng.normal(0, 1, (k, dd))
    Xa = np.concatenate([base[c] + rng.normal(0, .05, (12, dd)) for c in range(k)])
    ya = np.repeat(np.arange(k), 12)
    Qe = np.eye(dd)
    a_ = 2.0
    Qe[:2, :2] = [[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]
    Xb = np.concatenate([(base[c] + rng.normal(0, .05, (12, dd))) @ Qe.T for c in range(k)])
    yb = ya.copy()
    classes = list(range(k))
    res = run_layer(Xa, ya, Xb, yb, classes, 20, 5)
    assert res['loo']['a2b'] == 1.0 and res['rms_real'] < res['null']['rms']['p95'], res
    assert res['spectrum']['c1'] > res['r_null']['c1_p95'], (res['spectrum'], res['r_null'])
    assert verdict_from(res['rms_real'], res['null']['rms']['p95'], res['loo'],
                        res['null']['shuf']['p95'], res['spectrum']['c1'], res['r_null']['c1_p95']) == 'FRAME-IDENTIFIABLE'
    print(f"SELFTEST-1 concentrated rotation ok (loo=1.0, c1={res['spectrum']['c1']}, sig2={res['sig2_ratio']})")
    # 1b) Haar-diffuse rotation -> alignment works but c1 must NOT be significant
    Qh = np.linalg.qr(rng.normal(size=(dd, dd)))[0]
    if np.linalg.det(Qh) < 0:
        Qh[:, 0] *= -1.0
    Xc = np.concatenate([(base[c] + rng.normal(0, .05, (12, dd))) @ Qh.T for c in range(k)])
    res_h = run_layer(Xa, ya, Xc, yb, classes, 20, 6)
    assert res_h['loo']['a2b'] == 1.0 and res_h['rms_real'] < res_h['null']['rms']['p95'], res_h
    assert not (res_h['spectrum']['c1'] > res_h['r_null']['c1_p95']), res_h['spectrum']
    assert verdict_from(res_h['rms_real'], res_h['null']['rms']['p95'], res_h['loo'],
                        res_h['null']['shuf']['p95'], res_h['spectrum']['c1'], res_h['r_null']['c1_p95']) == 'FRAME-ALIGN-ONLY'
    print(f"SELFTEST-1b diffuse rotation -> ALIGN-ONLY ok (c1={res_h['spectrum']['c1']} vs p95={res_h['r_null']['c1_p95']})")
    # 2) DC artefact reproduction: big shared DC -> raw diffuses; centered recovers
    dcvec = rng.normal(0, 1, dd) * 50
    Xa2 = Xa + dcvec[None, :]
    Xb2 = Xb + dcvec[None, :]
    info_raw = centered_configs(Xa2, ya, Xb2, yb, classes)
    s_centered = np.linalg.svd(info_raw['Ca_c'].T @ info_raw['Cb_c'], compute_uv=False)
    assert s_centered[1] / s_centered[0] > 0.3, s_centered[:3]  # centering cancels DC
    # uncentered cross-cov is DC-dominated:
    Ca_raw = centroids(Xa2, ya, classes)
    Cb_raw = centroids(Xb2, yb, classes)
    s_raw = np.linalg.svd(Ca_raw.T @ Cb_raw, compute_uv=False)
    assert s_raw[1] / s_raw[0] < 0.05, s_raw[:3]
    print(f"SELFTEST-2 DC artefact ok (raw sig2/sig1={s_raw[1]/s_raw[0]:.4f}, centered={s_centered[1]/s_centered[0]:.4f})")
    # 3) verdict branches
    for args in [(.1, .5, {'a2b': .9, 'b2a': .9}, .5, .9, .5), (.1, .5, {'a2b': .9, 'b2a': .9}, .5, .2, .5),
                 (.9, .5, {'a2b': .1, 'b2a': .1}, .5, .2, .5), (.1, .5, {'a2b': .9, 'b2a': .1}, .5, .2, .5)]:
        assert isinstance(report(verdict_from(*args)), str)
    print('SELFTEST-3 verdict branches ok')
    # 4) material generator
    rows = gen_material()
    assert len(rows) == 66 * 4 and len({r['item_id'] for r in rows}) == 66
    assert {r['ask'] for r in rows} == {'color', 'size', 'texture', 'combined'}
    print(f'SELFTEST-4 material generator ok (132 items x 4 asks = {len(rows)} rows)')
    print('P3G-SELFTEST-OK')


def main(smoke=False):
    n_null = SMOKE_NULL if smoke else N_NULL
    d = np.load(NPZ, allow_pickle=False)
    classes = list(COLORS)
    ya = d['ta_base'].astype(str)
    yb = d['ta_conflict'].astype(str)
    res, tech = {}, {}
    for ln, (ka, kb) in (('L39', ('H_base_L39', 'H_conflict_L39')),
                         ('L20', ('H_base_L20', 'H_conflict_L20'))):
        res[ln] = run_layer(d[ka], ya, d[kb], yb, classes, n_null, SEED + (0 if ln == 'L39' else 1))
        print(f"{ln}: rms={res[ln]['rms_real']} (p95={res[ln]['null']['rms']['p95']}) "
              f"loo={res[ln]['loo']} c1={res[ln]['spectrum']['c1']} "
              f"(c1_p95={res[ln]['r_null']['c1_p95']}) sig2={res[ln]['sig2_ratio']}", flush=True)
    m = res['L39']
    vname = verdict_from(m['rms_real'], m['null']['rms']['p95'], m['loo'],
                         m['null']['shuf']['p95'], m['spectrum']['c1'], m['r_null']['c1_p95'])
    vmsg = report(vname)
    material_generated = False
    if vname in ('FRAME-ALIGN-ONLY', 'FRAME-NONE', 'MIXED') and not smoke:
        rows = gen_material()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'materials.jsonl').write_text(
            '\n'.join(json.dumps(x, ensure_ascii=False) for x in rows) + '\n', encoding='utf-8')
        material_generated = True
    eclass = {'FRAME-IDENTIFIABLE': 'E1', 'FRAME-ALIGN-ONLY': 'E1',
              'FRAME-NONE': 'E1', 'MIXED': 'D16'}[vname]
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke, detail=res, tech=tech,
               material_generated=material_generated,
               prereg='COLOUR_P3G_GLM9_FRAMEID_PREREG_v1.md',
               upstream='P3e (3846) DC correction; P3d (3844) unidentifiability re-examined on centered configs',
               next_step='FRAME-IDENTIFIABLE → 坐标架 R 可识别，提取旋转结构；否则高秩材料采集排期')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3G-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3g done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
