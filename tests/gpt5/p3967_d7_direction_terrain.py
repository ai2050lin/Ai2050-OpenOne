# -*- coding: utf-8 -*-
"""P3967 (S5/D7): direction-space penalty terrain mapping.
R1 angle-tuning curves (v = off*cos + u*|off|*sin, per-sentence planes),
R2 dose curve (alpha*off), R3 random-direction seed family,
R4 GLM delta-unit symmetry check at L36 (clearance removal prediction).
Prereg: research/glm5/docs/P3967_S5_D7_DIRECTION_TERRAIN_PREREG_v1.md
Discipline: (pos==0)&vb; 3955 CE protocol via p3966.loss_forward_inj;
norm-matched rotation; serial Qwen -> GLM.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order        # noqa: E402
import p6x_mlp_carrier as p6x                                   # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                   # noqa: E402
from p3966_d6_sent_offset import (loss_forward_inj, capture_hh,  # noqa: E402
                                  unit_scores)
from p3955_s35_value_precision import loss_forward as loss_3955  # noqa: E402

OUT = Path('tests/gpt5/result/p3967_d7_direction_terrain')
SEED = 39671
RPT64 = Path('tests/gpt5/result/p3964_d4_dose_hetero/report.json')
ANCH_G_NAT, ANCH_G_D = 4.0336, -0.1078
ANCH_Q_D = 0.1385
G_ANCH_NAT, G_ANCH_D, G_ANCH_Q = 0.001, 0.005, 0.02
G_ANGLE = 0.05
G_UNIT = 0.05
G_RAND = 0.15
THETAS = [15.0, 30.0, 60.0, 90.0]
N_PLANES = 3
DOSES = [0.25, 0.5, 1.0, 2.0]
T0 = 0.0


def rot_family(off, planes_us):
    """Rotation vectors. off: (n,d). planes_us: list of (n,d) unit vectors
    orthogonal to off (per sentence). Returns dict theta -> (n,d)."""
    out = {}
    nrm = np.linalg.norm(off, axis=1, keepdims=True)
    for th in THETAS:
        c, s = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
        vs = []
        for p in range(len(planes_us)):
            v = off * c + planes_us[p] * nrm * s
            vs.append(v)
        out[th] = vs
    out[180.0] = [-off]
    return out


def ortho_planes(off, n_planes, rng):
    """Per-sentence random unit vectors orthogonal to off rows."""
    us = []
    for _ in range(n_planes):
        g = rng.normal(size=off.shape)
        g = g - (g * off).sum(1, keepdims=True) * off / (
            np.linalg.norm(off, axis=1, keepdims=True) ** 2 + 1e-12)
        g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
        us.append(g)
    return us


def rand_dirs(off, rng):
    """Norm-matched random directions per sentence."""
    out = np.empty_like(off)
    for i in range(off.shape[0]):
        v = off[i]
        nrm = float(np.linalg.norm(v))
        g = rng.normal(size=v.shape[0])
        out[i] = g / (np.linalg.norm(g) + 1e-12) * nrm
    return out


def rows(a):
    return [np.asarray(x) for x in a]


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    rng = np.random.default_rng(SEED)
    r64 = json.loads(RPT64.read_text(encoding='utf-8'))
    Lstar_q = r64['frozen']['Lstar']
    top16q = r64['frozen']['top16']
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(Lstar_q=Lstar_q, top16_q=top16q, seed=SEED,
                           thetas=THETAS, n_planes=N_PLANES, doses=DOSES))
    # ================= PART Q: Qwen3-14B =================
    from kv_bf_qwen14 import Engine as QEngine
    qm = QEngine()
    try:
        enc_n = [qm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        nat_states = pos0_states3(qm, enc_n, len(qm.layers))
        ko_states = pos0_states3(qm, enc_n, len(qm.layers), ko_layer=Lstar_q,
                                 ko_idx=top16q)
        off38 = (nat_states['out'][38] - ko_states['out'][38]).astype(
            np.float64)
        res['q_off_norm'] = round(
            float(np.linalg.norm(off38, axis=1).mean()), 1)
        planes = ortho_planes(off38, N_PLANES, rng)
        rot = rot_family(off38, planes)
        rand_s = {s: rand_dirs(off38, rng) for s in (2, 3, 4)}
        print(f'Q vectors ready ({time.time() - T0:.0f}s)', flush=True)

        arms_q = [('NAT', dict()),
                  ('KO16', dict(ko_layer=Lstar_q, ko_idx=top16q))]
        for th, vs in rot.items():
            tag = 'R180' if th == 180.0 else f'R{int(th)}'
            for p, v in enumerate(vs):
                arms_q.append((f'KO16+{tag}P{p}',
                               dict(ko_layer=Lstar_q, ko_idx=top16q,
                                    off_layer=38, off_rows=rows(v))))
        for a in DOSES:
            arms_q.append((f'KO16+OFFa{a}',
                           dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=38,
                                off_rows=rows(off38 * a))))
        for s, v in rand_s.items():
            arms_q.append((f'KO16+RANDs{s}',
                           dict(ko_layer=Lstar_q, ko_idx=top16q,
                                off_layer=38, off_rows=rows(v))))
        res['Q_arms'] = {}
        for aname, kw in arms_q:
            lr = loss_forward_inj(qm, neutral, **kw)
            res['Q_arms'][aname] = lr
            print(f'Q {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natq = res['Q_arms']['NAT']['loss']
        res['Q_d'] = {a: round(res['Q_arms'][a]['loss'] - natq, 4)
                      for a in res['Q_arms'] if a != 'NAT'}
        print('Q d:', json.dumps(res['Q_d']), flush=True)
    finally:
        qm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= PART G: GLM4-9B =================
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        assert int(eo[0]) == 8833
        top16g = [int(x) for x in eo[:16]]
        res['frozen']['top16_g_head'] = top16g[:4]
        enc_g = [gm.tok.encode(s, add_special_tokens=False)
                 for s in neutral]
        gnat = pos0_states3(gm, enc_g, len(gm.layers))
        gko = pos0_states3(gm, enc_g, len(gm.layers), ko_layer=4,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        res['g_off_norm'] = round(
            float(np.linalg.norm(off36, axis=1).mean()), 1)
        planes_g = ortho_planes(off36, 2, rng)
        rot_g = rot_family(off36, planes_g)
        # R4: delta units at L36
        nat_hh = capture_hh(gm, neutral, 36)
        ko_hh = capture_hh(gm, neutral, 36, ko_layer=4, ko_idx=top16g)
        delta_units, scores = unit_scores(gm, 36, nat_hh, ko_hh)
        res['G_delta_units'] = dict(top16=delta_units[:16],
                                    score_head=scores[:16])
        rng2 = np.random.default_rng(SEED + 1)
        rand_u = [int(x) for x in rng2.choice(gm.inter, 16, replace=False)]
        arms_g = [('NAT', dict()),
                  ('KO16', dict(ko_layer=4, ko_idx=top16g))]
        for th, vs in rot_g.items():
            tag = 'R180' if th == 180.0 else f'R{int(th)}'
            for p, v in enumerate(vs):
                arms_g.append((f'KO16+{tag}P{p}',
                               dict(ko_layer=4, ko_idx=top16g,
                                    off_layer=36, off_rows=rows(v))))
        arms_g += [
            ('KO16+KOd16@36', dict(ko_layer=4, ko_idx=top16g,
                                   ko_layer2=36, ko_idx2=delta_units[:16])),
            ('KO16+KOd4@36', dict(ko_layer=4, ko_idx=top16g,
                                  ko_layer2=36, ko_idx2=delta_units[:4])),
            ('KO16+KORAND16@36', dict(ko_layer=4, ko_idx=top16g,
                                      ko_layer2=36, ko_idx2=rand_u)),
        ]
        res['G_arms'] = {}
        for aname, kw in arms_g:
            lr = loss_forward_inj(gm, neutral, **kw)
            res['G_arms'][aname] = lr
            print(f'G {aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['G_arms']['NAT']['loss']
        res['G_d'] = {a: round(res['G_arms'][a]['loss'] - natg, 4)
                      for a in res['G_arms'] if a != 'NAT'}
        print('G d:', json.dumps(res['G_d']), flush=True)
        a_nat = loss_3955(gm, neutral)['loss']
        a_ko = loss_3955(gm, neutral, ko_idx=top16g)['loss']
        res['G_anchor'] = dict(frozen_nat=round(a_nat, 4), inj_nat=natg,
                               nat_match=abs(natg - a_nat) <= G_ANCH_NAT,
                               d=round(a_ko - a_nat, 4))
        print(f'G anchor: frozen_nat={a_nat:.4f} inj_nat={natg} '
              f'({time.time() - T0:.0f}s)', flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    # ================= verdicts =================
    fails = []
    if not smoke:
        if not res['G_anchor']['nat_match']:
            fails.append('G-D7-anchor-nat')
        if not abs(res['G_anchor']['d'] - ANCH_G_D) < G_ANCH_D:
            fails.append('G-D7-anchor-gd')
        if not abs(res['Q_d']['KO16'] - ANCH_Q_D) < G_ANCH_Q:
            fails.append('G-D7-anchor-qd')
        qd, gd = res['Q_d'], res['G_d']
        # G-D7a angle tuning sharpness (both models)
        def angle_means(d, npl):
            near = [d[f'KO16+R{int(t)}P{p}'] for t in (15.0, 30.0)
                    for p in range(npl)]
            far = [d[f'KO16+R{int(t)}P{p}'] for t in (60.0, 90.0)
                   for p in range(npl)]
            return float(np.mean(near)), float(np.mean(far))
        qn, qf = angle_means(qd, N_PLANES)
        gn_, gf = angle_means(gd, 2)
        res['angle_means'] = dict(qwen_near=round(qn, 4),
                                  qwen_far=round(qf, 4),
                                  glm_near=round(gn_, 4),
                                  glm_far=round(gf, 4),
                                  mirror_q=qd['KO16+R180P0'],
                                  mirror_g=gd['KO16+R180P0'])
        if not (qn < qf - G_ANGLE and gn_ < gf - G_ANGLE):
            fails.append('G-D7a')
        # G-D7b dose optimality (Qwen)
        if not (qd['KO16+OFFa2.0'] > qd['KO16+OFFa1.0']
                and qd['KO16+OFFa0.5'] > qd['KO16+OFFa1.0']):
            fails.append('G-D7b')
        # G-D7c GLM delta-unit clearance removal
        if not (gd['KO16+KOd16@36'] > gd['KO16'] + G_UNIT):
            fails.append('G-D7c')
        # G-D7d random-direction seed family consistency (in-session 3 seeds)
        rs = [qd['KO16+RANDs2'], qd['KO16+RANDs3'], qd['KO16+RANDs4']]
        res['rand_family'] = rs
        if not (max(rs) - min(rs) < G_RAND):
            fails.append('G-D7d')
    res['verdict'] = ('SMOKE-SKIP' if smoke else
                      ('ALL-PASS' if not fails else 'FAILED'))
    res['failed_gates'] = fails
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    print(f'done: {res["verdict"]} failed={fails} '
          f'wall={res["wall_min"]}min', flush=True)
    return res


def selftest():
    rng = np.random.default_rng(0)
    off = np.array([[3.0, 0.0], [0.0, 4.0]])
    us = ortho_planes(off, 2, rng)
    # orthogonality + unit norm
    for u in us:
        assert np.allclose((u * off).sum(1), 0, atol=1e-9)
        assert np.allclose(np.linalg.norm(u, axis=1), 1, atol=1e-9)
    rot = rot_family(off, us)
    # theta=0 equivalent: cos=1 -> off (checked via R15 small angle? use math)
    v90 = rot[90.0][0]
    assert np.allclose(np.abs(v90), np.abs(us[0] * np.array(
        [[3.0], [4.0]])), atol=1e-9)          # off*sin90 replaced by u*|off|
    assert np.allclose(np.linalg.norm(v90, axis=1),
                       np.linalg.norm(off, axis=1), atol=1e-9)
    v15 = rot[15.0][0]
    assert np.allclose(np.linalg.norm(v15, axis=1),
                       np.linalg.norm(off, axis=1), atol=1e-9)
    # cos15 component along off
    c15 = np.cos(np.deg2rad(15.0))
    assert np.allclose(v15[0][0], 3.0 * c15, atol=1e-9)
    # mirror: theta=180 = -off
    assert np.allclose(rot[180.0][0], -off, atol=1e-9)
    # all rotation angles norm-matched
    for th, vs in rot.items():
        for v in vs:
            assert np.allclose(np.linalg.norm(v, axis=1),
                               np.linalg.norm(off, axis=1), atol=1e-9)
    # rand_dirs norm-matched
    r = rand_dirs(off, rng)
    assert np.allclose(np.linalg.norm(r, axis=1), [3.0, 4.0], atol=1e-9)
    # dose scaling
    assert np.allclose(off * 0.5, [[1.5, 0.0], [0.0, 2.0]])
    # reuse p3966 invariants
    _, rnd, _ = __import__('p3966_d6_sent_offset',
                           fromlist=['make_triplet']).make_triplet(
        off, np.zeros_like(off), rng)
    assert np.allclose(np.linalg.norm(rnd, axis=1), [3.0, 4.0], atol=1e-9)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
