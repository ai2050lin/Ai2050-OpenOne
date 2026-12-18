"""P4258: #7722 localization - KO attribution + weight profile (P4253 target).

Questions: (1) identity - why was unit 7722 never selected into any
preregistered group (rank evidence); (2) pathway - gate/up read + down
write head-block profile (P3988 caliber); (3) attribution - is its FC4_CUT5
residual deviation compensatory (KO arms).

Protocol verbatim from p4252_t6_cascade (core4 + constants + engine sha).
Anchors: P4253 same-day d values (TOL 0.02) + capture bit-identity vs
p4253 captures.npz (strongest, P4257 lesson: GPU frozen anchors must be
same-day; P4253 ran 2026-12-15 on this machine).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order       # noqa: E402
import p6x_mlp_carrier as p6x                                  # noqa: E402
import p6c_isa_expanded as p6cA                                # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                  # noqa: E402
import p4252_t6_cascade as P52                                 # noqa: E402

OUT = Path('tests/glm5/result/p4258_u7722')
PREV = Path('tests/glm5/result/p4253_t6_cascade')
U = 7722
TOP3 = [7722, 62, 1799]
ANCH = {'MI@1': 1.7937, 'FC4_MI': 2.6012, 'FC4_CUT5_MI': 2.6181,
        'FGAIN_FC4_CUT5': 0.8249}
TOL = 0.02
FROZEN_RESID = 0.2033
MLP_COMP_TOTAL = 0.8075
HEAD_DIM = 128
REF_HEADS = {'H14': {14}, 'inj_read': {30, 1, 19, 11},
             'comp_heads': {14, 4, 8, 5, 21}}
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def deviator_ranks(caps_nat, caps_cond, probe=(7722, 7361, 62, 1799,
                                               4131, 13637, 722, 11864)):
    """Mean-abs deviation ranking of units between two captures."""
    dev = np.abs(caps_cond.astype(np.float64)
                 - caps_nat.astype(np.float64)).mean(axis=0)
    order = np.argsort(-dev)
    rank = {int(u): int(np.where(order == u)[0][0]) + 1 for u in probe}
    vals = {int(u): round(float(dev[u]), 1) for u in probe}
    top12 = [(int(i), round(float(dev[i]), 1)) for i in order[:12]]
    return rank, vals, top12


def head_tops(vec, k=5, head_dim=HEAD_DIM):
    """Head-block norms of a d_model vector -> (top-k head ids, norms)."""
    v = np.asarray(vec, dtype=np.float64)
    hh = v.reshape(-1, head_dim)
    norms = np.linalg.norm(hh, axis=1)
    order = np.argsort(-norms)
    return [int(i) for i in order[:k]], norms


def unit_profile(gm, unit):
    """P3988 weight profile for one MLP unit at L38 (fused gate_up,
    gate=first half) + down column. Requires block context."""
    with gm.block(P52.HH_LAYER) as layer:
        W = (layer.mlp.gate_up_proj.weight.detach().float()
             .cpu().numpy())
        D = (layer.mlp.down_proj.weight.detach().float()
             .cpu().numpy())
    dff2, d_model = W.shape
    assert dff2 % 2 == 0
    dff = dff2 // 2
    wg, wu = W[:dff][unit], W[dff:][unit]
    wd = D[:, unit]
    g_top, g_norms = head_tops(wg)
    u_top, u_norms = head_tops(wu)
    d_top, d_norms = head_tops(wd)
    return dict(wg_norm=round(float(np.linalg.norm(wg)), 3),
                wu_norm=round(float(np.linalg.norm(wu)), 3),
                wd_norm=round(float(np.linalg.norm(wd)), 3),
                wg_top=g_top, wu_top=u_top, wd_top=d_top,
                wg_h14=round(float(g_norms[14]), 3),
                wu_h14=round(float(u_norms[14]), 3),
                wd_h14=round(float(d_norms[14]), 3))


def overlap(tops):
    return {k: len(set(tops) & v) for k, v in REF_HEADS.items()}


def collect(gm, neutral, smoke):
    """All loss arms + captures. Protocol verbatim P52.collect."""
    mat_iso = p6x.true_material(p6cA, gm, False)['iso']
    eo = energy_order(gm, mat_iso, 8833)
    top16g = [int(x) for x in eo[:16]]
    enc = [gm.tok.encode(s, add_special_tokens=False) for s in neutral]
    gnat = pos0_states3(gm, enc, len(gm.layers))
    gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=P52.KO_LAYER,
                       ko_idx=top16g)
    off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
    mi = -off36
    hh_nat0 = P52.core4(gm, neutral, P52.KO_LAYER, None, 36, None,
                        capture=True)
    FG = [(P52.GAIN3, hh_nat0[:, P52.GAIN3])]
    FC4 = [(P52.COMP4, hh_nat0[:, P52.COMP4])]
    F7 = [([U], hh_nat0[:, [U]])]
    FC5 = [(P52.COMP4 + [U], hh_nat0[:, P52.COMP4 + [U]])]
    FC7 = [(P52.COMP4 + TOP3, hh_nat0[:, P52.COMP4 + TOP3])]
    CUT5 = (P52.AMP_LAYER, P52.TOP5_HEADS)
    arms = [
        ('NAT', None, None, None, None),
        ('MI@1', top16g, rows(1.0 * mi), None, None),
        ('MI_RERUN', top16g, rows(1.0 * mi), None, None),
        ('FGAIN', top16g, rows(1.0 * mi), (P52.HH_LAYER, FG), None),
        ('FC4_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, FC4), None),
        ('FC4_CUT5_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, FC4),
         CUT5),
        ('FGAIN_FC4_CUT5', top16g, rows(1.0 * mi), (P52.HH_LAYER, FG + FC4),
         CUT5),
        ('F7722_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, F7), None),
        ('FC5_7722_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, FC5), None),
        ('FC7_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, FC7), None),
        ('FGAIN_FC4_7722_CUT5', top16g, rows(1.0 * mi),
         (P52.HH_LAYER, FG + FC5), CUT5),
    ]
    raw = {}
    for name, kidx, orows, fz, hc in arms:
        loss = P52.core4(gm, neutral, P52.KO_LAYER, kidx, 36, orows,
                         fz_layer=fz[0] if fz else None,
                         fz_groups=fz[1] if fz else None, head_cut=hc)
        raw[name] = loss
        print(f'A {name}: CE={loss:.4f} ({time.time() - T0:.0f}s)',
              flush=True)
    caps = {}
    for name, kidx, orows, fz, hc in [
            ('NAT', None, None, None, None),
            ('MI', top16g, rows(1.0 * mi), None, None),
            ('FC4_CUT5_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, FC4),
             CUT5),
            ('FC5_7722_CUT5_MI', top16g, rows(1.0 * mi),
             (P52.HH_LAYER, FC5), CUT5)]:
        caps[name] = P52.core4(gm, neutral, P52.KO_LAYER, kidx, 36, orows,
                               fz_layer=fz[0] if fz else None,
                               fz_groups=fz[1] if fz else None,
                               head_cut=hc, capture=True)
        print(f'C {name}: {caps[name].shape} '
              f'({time.time() - T0:.0f}s)', flush=True)
    # rank evidence (why never selected)
    r_mi, v_mi, top_mi = deviator_ranks(caps['NAT'], caps['MI'])
    r_cut, v_cut, top_cut = deviator_ranks(caps['NAT'], caps['FC4_CUT5_MI'])
    eo_rank = int(np.where(np.asarray(eo) == U)[0][0]) + 1
    ranks = dict(eo8833=eo_rank, mi_capture=r_mi, cut5_capture=r_cut,
                 mi_vals=v_mi, cut5_vals=v_cut,
                 mi_top12=top_mi, cut5_top12=top_cut)
    meta = dict(inj_norm=round(float(np.linalg.norm(mi, axis=1).mean()), 1),
                top16g=top16g, n_mat=len(neutral), U=U)
    return raw, caps, meta, ranks


def verdict(raw, ranks):
    d = {a: round(raw[a] - raw['NAT'], 4) for a in raw}
    rep = dict(anchors={}, gates={}, d=d, raw=raw, ranks=ranks)
    ok = True
    g0 = float(abs(raw['MI@1'] - raw['MI_RERUN']))
    rep['anchors']['ga0_dev'] = g0
    ok &= (g0 == 0.0)
    for k, v in ANCH.items():
        dev = abs(d[k] - v)
        rep['anchors'][k] = dict(d=d[k], anch=v, dev=round(dev, 4))
        ok &= (dev < TOL)
    rep['ga_pass'] = bool(ok)
    # G-K1 compensation
    dk = round(d['FC5_7722_MI'] - d['FC4_MI'], 4)
    rep['gates']['gk1_d7722'] = dk
    g_k1 = bool(dk >= 0.05)
    # G-K2 broadband attribution
    d62 = round(d['FC7_MI'] - d['FC5_7722_MI'], 4)
    resid_frac = round(1.0 - (dk + d62) / MLP_COMP_TOTAL, 4)
    rep['gates']['gk2'] = dict(d62_1799=d62, resid_frac=resid_frac)
    # G-K3 full-chain residual
    resid_new = round(abs(d['FGAIN_FC4_7722_CUT5'] - d['FGAIN']), 4)
    dresid = round(FROZEN_RESID - resid_new, 4)
    rep['gates']['gk3'] = dict(resid_new=resid_new, delta=dresid,
                               frozen=FROZEN_RESID)
    if not ok:
        rep['verdict'] = 'ANCHOR_FAIL'
    elif g_k1 and dresid >= 0.05:
        rep['verdict'] = '7722_COMPENSATOR_WIDEBAND_ATTRIBUTED'
    elif g_k1:
        rep['verdict'] = '7722_COMPENSATOR_LOCAL'
    else:
        rep['verdict'] = '7722_DEVIATION_NON_COMPENSATORY'
    return rep


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    stage = 'smoke' if smoke else 'main'
    try:
        raw, caps, meta, ranks = collect(gm, neutral, smoke)
    finally:
        del gm
        import torch
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / 'captures.npz', **caps)
    (OUT / f'raw_{stage}.json').write_text(
        json.dumps(dict(raw=raw, meta=meta, ranks=ranks),
                   ensure_ascii=False, indent=1), encoding='utf-8')
    print('raw saved', flush=True)
    # weight profile (cheap, offline from weights; after data is on disk)
    prof = {}
    if not smoke:
        from kv_bf_glm9 import Engine as GEngine
        gm2 = GEngine()
        try:
            for u in [U, 7361, 62, 1799, 4131, 13637, 722, 11864]:
                p = unit_profile(gm2, u)
                p['overlap_in'] = overlap(p['wg_top'])
                p['overlap_out'] = overlap(p['wd_top'])
                prof[u] = p
                print(f'P {u}: wg={p["wg_norm"]:.2f} wg_top={p["wg_top"]} '
                      f'wd_top={p["wd_top"]}', flush=True)
        finally:
            del gm2
            import torch
            torch.cuda.empty_cache()
    if smoke:
        print('smoke done (no verdict)', flush=True)
        return
    # G-A2 capture bit-identity vs P4253 (same-day, strongest anchor)
    z = np.load(PREV / 'captures.npz')
    bit = {}
    for k in ('NAT', 'MI', 'FC4_CUT5_MI'):
        bit[k] = float(np.abs(caps[k] - z[k]).max())
    print('capture bit-identity:', bit, flush=True)
    rep = verdict(raw, ranks)
    rep['meta'] = meta
    rep['profile'] = prof
    rep['anchors']['capture_bit'] = bit
    if any(v != 0.0 for v in bit.values()):
        rep['verdict'] = 'ANCHOR_FAIL'
        rep['anchors']['ga_pass'] = False
    rep['frozen'] = dict(script=Path(__file__).name)
    rep['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', rep['verdict'], flush=True)
    print(json.dumps(rep['gates'], ensure_ascii=False), flush=True)


def run_selftest():
    # trap-E: preregistration prior
    assert U not in P52.GAIN3 + P52.COMP4 + P52.COMP5P3, 'trap-E prior'
    assert sorted(TOP3) == [62, 1799, 7722]
    # trap-A: deviator ranking reproduces P4253 frozen values (real anchor)
    z = np.load(PREV / 'captures.npz')
    r, v, top12 = deviator_ranks(z['NAT'], z['FGAIN_FC4_CUT5'])
    assert top12[0][0] == U and abs(top12[0][1] - 387.4) <= 1.0, \
        f'trap-A u7722 {top12[0]}'
    assert top12[1][0] == 62 and abs(top12[1][1] - 147.2) <= 1.0, \
        f'trap-A 62 {top12[1]}'
    assert top12[2][0] == 1799, f'trap-A 1799 {top12[2]}'
    print('trap-A deviator ranks PASS', top12[:4])
    # trap-B: head_tops on synthetic fused gate_up (own head_dim path)
    rng = np.random.default_rng(4258)
    dff, d_model = 16, 256
    hh_dim = 32
    W = rng.standard_normal((2 * dff, d_model)) * 0.1
    plant = np.zeros((2 * dff, d_model))
    gate_row = np.zeros(d_model)
    gate_row.reshape(-1, hh_dim)[3] = 5.0        # head 3 dominant in gate
    up_row = np.zeros(d_model)
    up_row.reshape(-1, hh_dim)[6] = 4.0          # head 6 dominant in up
    plant[5, :] = gate_row                       # unit 5 gate
    plant[dff + 5, :] = up_row                   # unit 5 up
    W = W + plant
    vec_g = W[:dff][5]
    tops, norms = head_tops(vec_g, k=3, head_dim=hh_dim)
    assert tops[0] == 3, f'trap-B gate top {tops}'
    vec_u = W[dff:][5]
    tops_u, _ = head_tops(vec_u, k=3, head_dim=hh_dim)
    assert tops_u[0] == 6, f'trap-B up top {tops_u}'
    print('trap-B head_tops PASS')
    # trap-C: rank function
    eo = [8833, 10, 20, 30, U]
    assert int(np.where(np.asarray(eo) == U)[0][0]) + 1 == 5
    print('trap-C rank PASS')
    # trap-D: verdict branches
    toy = dict(NAT=4.0, **{'MI@1': 5.7937, 'MI_RERUN': 5.7937}, FGAIN=4.55,
               FC4_MI=6.6012, FC4_CUT5_MI=6.6181, FGAIN_FC4_CUT5=4.8249,
               F7722_MI=5.0, FC5_7722_MI=6.7512, FC7_MI=6.9512,
               FGAIN_FC4_7722_CUT5=4.63)
    r = verdict(toy, {})
    assert r['ga_pass'], r['anchors']
    assert r['gates']['gk1_d7722'] == 0.15 and r['gates']['gk1_d7722'] >= 0.05
    # resid_new = |4.63-4.55| = 0.08 -> delta = 0.2033-0.08 = 0.1233 >= 0.05
    assert r['verdict'] == '7722_COMPENSATOR_WIDEBAND_ATTRIBUTED', r['verdict']
    toy2 = dict(toy, FGAIN_FC4_7722_CUT5=4.53)   # resid 0.02 -> delta .1833?
    # resid_new = |4.53-4.55| = 0.02, delta = 0.1833 >= 0.05 -> still wideband
    r2 = verdict(toy2, {})
    assert r2['verdict'] == '7722_COMPENSATOR_WIDEBAND_ATTRIBUTED'
    toy3 = dict(toy, FC5_7722_MI=6.61)           # dk = 0.009 < 0.05
    r3 = verdict(toy3, {})
    assert r3['verdict'] == '7722_DEVIATION_NON_COMPENSATORY', r3['verdict']
    toy4 = dict(toy, FGAIN_FC4_7722_CUT5=4.555)  # resid .005 -> ok wideband
    # branch: dk>=0.05 but delta<0.05 -> LOCAL
    toy5 = dict(toy, FGAIN=4.58, FGAIN_FC4_7722_CUT5=4.56)
    # resid_new = |4.56-4.58| = 0.02 -> delta = 0.1833 -> wideband; need
    # resid_new close to frozen: FGAIN=4.6, CUT=4.575 -> resid=.025? no.
    # construct: resid_new = 0.19 -> delta = 0.0133 < 0.05 -> LOCAL
    toy5 = dict(toy, FGAIN=4.55, FGAIN_FC4_7722_CUT5=4.74)
    r5 = verdict(toy5, {})
    assert r5['verdict'] == '7722_COMPENSATOR_LOCAL', r5['verdict']
    toy6 = dict(toy, **{'MI@1': 5.90, 'MI_RERUN': 5.90})
    assert verdict(toy6, {})['verdict'] == 'ANCHOR_FAIL'
    print('trap-D verdict branches PASS')
    print('selftest OK')


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if arg == 'selftest':
        run_selftest()
    elif arg == 'smoke':
        main(smoke=True)
    elif arg == 'main':
        main(smoke=False)
    else:
        print('usage: p4258_u7722.py [selftest|smoke|main]')
