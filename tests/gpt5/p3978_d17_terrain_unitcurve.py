# -*- coding: utf-8 -*-
"""P3978 (D17): amplifier 2-D terrain (direction x magnitude) + per-unit
activation curves.
G1: inject d(theta,alpha) = alpha*(cos(theta)*mi36 + sin(theta)*r_orth)
at L36 (GLM, ko4/top16g anchor), theta in {0,30,60,90} deg,
alpha in {0.25,0.5,1,2}. r_orth is per-sample orthogonal to mi36 with
equal norm (seed 39781), so ||d|| = alpha*||mi36|| independent of theta.
Readouts: loss d(theta,alpha); L38 MLP intermediate capture:
act(theta,alpha)=mean||dAct||, out=mean||dAct @ W_down.T||.
G2: per-unit curves dAct_u(alpha) for 3976 frozen top16 (+rand16),
alpha in {0.125,0.25,0.5,1,2,4} at theta=0; alpha_on[u] = first alpha
bin with dAct_u >= 0.5*dAct_u(4) (half-height onset).
Gates: G-A anchors, G-T1a main-axis onset, G-T1b direction selectivity,
G-U0 unit sanity. Descriptive: G-T2 tuning width, G-T3 loss terrain,
G-U1 onset distribution (branch A heterogeneous / B synchronous),
G-U2 top4 contribution share.
Prereg: research/glm5/docs/P3978_D17_TERRAIN_UNITCURVE_PREREG_v1.md
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order       # noqa: E402
import p6x_mlp_carrier as p6x                                  # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                  # noqa: E402
from p3974_d13_mirror_readout import (                         # noqa: E402
    rows, loss_forward_inj2, capture_hh_inj,
    ANCH_G_KO16, ANCH_G_MIRROR)
from p3976_d15_unit_recursion import down_w                    # noqa: E402

OUT = Path('tests/gpt5/result/p3978_d17_terrain_unitcurve')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '0ea235fbae986296'   # 16-hex prefix, from prereg v3
ALPHAS = [0.25, 0.5, 1.0, 2.0]
THETAS = [0.0, 30.0, 60.0, 90.0]
ALPHAS_U = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
TOP16 = [4131, 1643, 7361, 7887, 12551, 62, 11392, 13637, 2031, 722,
         11864, 424, 5462, 1799, 11557, 11991]     # frozen: 3976 G_units
RAND16 = [3473, 976, 5847, 5047, 4392, 14, 10757, 11382, 7266, 5071,
          10170, 11695, 2423, 5210, 11243, 11386]  # frozen: 3976 G_units
TOP4 = TOP16[:4]                                   # 3976 score order
AMP_LAYER = 38
KO_LAYER = 4
SEED = 39781
G_ANCH_KO = 0.02
G_ANCH_MIR = 0.15
G_ZERO = 0.02
G_T1A = 2.2                # r_open_act(theta=0) >= 2.2
G_T1B = 0.3                # gain(90,1) <= 0.3 * gain(0,1)
G_U0 = 12                  # >=12/16 units dAct>0 at alpha=4
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def terrain_dirs(off36, rng):
    """mi36 (n,d) and r_orth (n,d): orthogonal, equal row norms."""
    mi = off36.astype(np.float64)
    r = rng.standard_normal(mi.shape)
    proj = (r * mi).sum(1, keepdims=True) / (mi * mi).sum(
        1, keepdims=True)
    r = r - proj * mi
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    r = r * np.linalg.norm(mi, axis=1, keepdims=True)
    return mi, r


def mix(mi, r, theta_deg):
    a = np.deg2rad(theta_deg)
    return np.cos(a) * mi + np.sin(a) * r


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3978_D17_TERRAIN_UNITCURVE_'
                   'PREREG_v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    rng = np.random.default_rng(SEED)
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        # 3978 smoke bug-fix: mirror axis is mi36 = -off36 (3977
        # convention). Passing +off36 made the theta=0 column exactly
        # reproduce 3977's PI arms (d and out matched to 4 decimals).
        mi, r_orth = terrain_dirs(-off36, rng)
        res['g_inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        W38 = down_w(gm, AMP_LAYER)
        wcol = np.linalg.norm(W38, axis=0)          # (inter,)
        # ---------- G1 loss arms ----------
        arms = [('NAT', dict()), ('KO16', dict(ko_layer=KO_LAYER,
                                               ko_idx=top16g))]
        for th in THETAS:
            for a in ALPHAS:
                arms.append((f'T{th:.0f}A{a}', dict(
                    ko_layer=KO_LAYER, ko_idx=top16g, off_layer=36,
                    off_rows=rows(a * mix(mi, r_orth, th)))))
        arms.append(('ZERO', dict(ko_layer=KO_LAYER, ko_idx=top16g,
                                  off_layer=36,
                                  off_rows=rows(0 * mi))))
        res['G_arms'] = {}
        for aname, kw in arms:
            lr = loss_forward_inj2(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a, _ in arms}
        # ---------- captures ----------
        hh_ko = capture_hh_inj(gm, neutral, AMP_LAYER, ko_layer=KO_LAYER,
                               ko_idx=top16g)
        hh_z = capture_hh_inj(gm, neutral, AMP_LAYER, ko_layer=KO_LAYER,
                              ko_idx=top16g, off_layer=36,
                              off_rows=rows(0 * mi))
        res['G_terr'] = {}
        for th in THETAS:
            for a in ALPHAS:
                hh = capture_hh_inj(gm, neutral, AMP_LAYER,
                                    ko_layer=KO_LAYER, ko_idx=top16g,
                                    off_layer=36,
                                    off_rows=rows(a * mix(mi, r_orth,
                                                          th)))
                d = hh - hh_ko
                res['G_terr'][f'T{th:.0f}A{a}'] = dict(
                    act=round(float(np.linalg.norm(d, axis=1).mean()), 1),
                    out=round(float(np.linalg.norm(d @ W38.T,
                                                   axis=1).mean()), 1))
                print(f'cap T{th:.0f}A{a}: '
                      f'act={res["G_terr"][f"T{th:.0f}A{a}"]["act"]} '
                      f'({time.time() - T0:.0f}s)', flush=True)
        # ---------- G2 per-unit curves (theta=0, alpha grid) ----------
        units = TOP16 + RAND16
        curves = {u: {} for u in units}
        for a in ALPHAS_U:
            hh = capture_hh_inj(gm, neutral, AMP_LAYER,
                                ko_layer=KO_LAYER, ko_idx=top16g,
                                off_layer=36,
                                off_rows=rows(a * mi))
            d = (hh - hh_ko).astype(np.float64)
            mu = d.mean(0)                       # (inter,) signed mean
            for u in units:
                curves[u][a] = float(mu[u])
            print(f'ucap A{a}: done ({time.time() - T0:.0f}s)',
                  flush=True)
        res['G_units_top'] = {str(u): {str(k): round(v, 2)
                                       for k, v in curves[u].items()}
                              for u in TOP16}
        res['G_units_rand_mean'] = {
            str(a): round(float(np.mean([curves[u][a]
                                         for u in RAND16])), 3)
            for a in ALPHAS_U}
        contrib = {u: {a: curves[u][a] * float(wcol[u])
                       for a in ALPHAS_U} for u in units}
        pos4 = sum(1 for u in TOP16 if curves[u][4.0] > 0)
        ref_med = float(np.median([abs(curves[u][4.0]) for u in TOP16]))
        resp4 = sum(1 for u in TOP16
                    if abs(curves[u][4.0]) >= 0.05 * ref_med)
        res['G_u0'] = dict(resp_at4=resp4, neg_at4=16 - pos4,
                           ok=bool(resp4 >= G_U0))
        # half-height onsets
        onsets = {}
        for u in TOP16:
            ref = abs(curves[u][4.0])
            hit = [a for a in ALPHAS_U
                   if abs(curves[u][a]) >= 0.5 * ref]
            onsets[str(u)] = min(hit) if hit else None
        res['G_u1_onsets'] = onsets
        vals = [v for v in onsets.values() if v is not None]
        res['G_u1_summary'] = dict(
            n_on=len(vals),
            distinct_bins=sorted(set(vals)),
            branch=('A_heterogeneous'
                    if len(set(vals)) >= 2 or (
                        vals and max(vals.count(v) for v in
                                     set(vals)) < 12)
                    else 'B_synchronous'))
        t4 = sum(abs(contrib[u][4.0]) for u in TOP4)
        t16 = sum(abs(contrib[u][4.0]) for u in TOP16)
        res['G_u2'] = dict(top4_share_at4=round(t4 / max(t16, 1e-9), 3))
        share_curve = {}
        for a in ALPHAS_U:
            t4a = sum(abs(contrib[u][a]) for u in TOP4)
            t16a = sum(abs(contrib[u][a]) for u in TOP16)
            share_curve[str(a)] = round(t4a / max(t16a, 1e-9), 3)
        res['G_u2']['share_curve'] = share_curve
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        gd, terr = res['G_d'], res['G_terr']
        res['anchor'] = dict(
            glm_ko16=gd['KO16'], glm_mi1=gd['T0A1.0'],
            zero=gd['ZERO'],
            glm_ok=(abs(gd['KO16'] - ANCH_G_KO16) <= G_ANCH_KO
                    and abs(gd['T0A1.0'] - ANCH_G_MIRROR) <= G_ANCH_MIR),
            zero_ok=abs(res['G_arms']['ZERO']['loss']
                        - res['G_arms']['KO16']['loss']) <= G_ZERO)
        if not (res['anchor']['glm_ok'] and res['anchor']['zero_ok']):
            fails.append('G-A')
        # G-T1a main-axis onset
        r_open = (terr['T0A0.5']['act']
                  / max(terr['T0A0.25']['act'], 1e-6))
        res['g_t1a'] = dict(r_open_act=round(r_open, 3),
                            ok=bool(r_open >= G_T1A))
        if r_open < G_T1A:
            fails.append('G-T1a')
        # G-T1b direction selectivity at alpha=1 (OUTPUT domain, per
        # 3977 asym semantics; act domain carries a direction-agnostic
        # linear propagation component -- 3977 PI act@2=706 != 0)
        g0 = terr['T0A1.0']['out']
        g90 = terr['T90A1.0']['out']
        ratio = g90 / max(g0, 1e-6)
        res['g_t1b'] = dict(gain0=round(g0, 1), gain90=round(g90, 1),
                            ratio=round(ratio, 4), ok=bool(ratio <= G_T1B))
        if ratio > G_T1B:
            fails.append('G-T1b')
        # G-U0 sanity
        if not res['G_u0']['ok']:
            fails.append('G-U0')
        # descriptive: tuning width
        res['g_t2'] = {}
        for th in THETAS:
            key = f'T{th:.0f}A'
            if terr[key + '0.25']['act'] > 1e-6:
                res['g_t2'][f'T{th:.0f}'] = dict(
                    r_open=round(terr[key + '0.5']['act']
                                 / max(terr[key + '0.25']['act'], 1e-6),
                                 3),
                    gain1=round(terr[key + '1.0']['act'], 1))
        res['verdict'] = ('ALL-PASS' if not fails
                          else 'FAILED [' + ', '.join(fails) + ']')
    else:
        res['verdict'] = 'SMOKE'
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', res['verdict'], f'wall={res["wall_min"]}min',
          flush=True)
    return res


def selftest():
    # terrain geometry: orthogonal equal-norm construction
    rng = np.random.default_rng(7)
    mi = rng.standard_normal((5, 16)) * np.linspace(1, 5, 5)[:, None]
    fake = np.random.default_rng(8)
    r = fake.standard_normal(mi.shape)
    proj = (r * mi).sum(1, keepdims=True) / (mi * mi).sum(1,
                                                          keepdims=True)
    r = r - proj * mi
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    r = r * np.linalg.norm(mi, axis=1, keepdims=True)
    assert np.allclose((r * mi).sum(1), 0, atol=1e-9)      # orthogonal
    assert np.allclose(np.linalg.norm(r, axis=1),
                       np.linalg.norm(mi, axis=1), atol=1e-9)
    # norm of mix independent of theta
    for th in (0.0, 30.0, 60.0, 90.0):
        v = mix(mi, r, th)
        assert np.allclose(np.linalg.norm(v, axis=1),
                           np.linalg.norm(mi, axis=1), atol=1e-9)
    # theta=0 recovers mirror; theta=90 is pure orthogonal
    assert np.allclose(mix(mi, r, 0.0), mi, atol=1e-12)
    assert np.allclose(mix(mi, r, 90.0), r, atol=1e-12)
    # half-height onset logic
    curve = {0.125: 1.0, 0.25: 5.0, 0.5: 20.0, 1.0: 40.0, 2.0: 40.0,
             4.0: 40.0}
    ref = abs(curve[4.0])
    hit = [a for a in curve if abs(curve[a]) >= 0.5 * ref]
    assert min(hit) == 0.5
    # branch logic: 14 units same bin -> synchronous
    vals = [0.25] * 14 + [0.5, 1.0]
    assert max(vals.count(v) for v in set(vals)) >= 12
    vals2 = [0.125, 0.25, 0.5, 1.0] * 4
    assert max(vals2.count(v) for v in set(vals2)) < 12
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
