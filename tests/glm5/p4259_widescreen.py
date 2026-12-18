"""P4259: broadband 0.2033 rescreen - KO-direction scan of MI deviation
spectrum rank4-20 in FGAIN_FC4 context (P4258 follow-up).

P4258 falsified "residual-deviator-magnitude = compensatory" (top3 all
injury-direction). This phase screens by clamp DIRECTION: per-unit KO on
top of GAIN3+COMP4 clamp; positive delta = compensatory candidate.
Protocol verbatim p4252_t6_cascade. Anchors: P4253 same-day d values +
capture bit-identity vs p4258 captures.npz (same day).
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

OUT = Path('tests/glm5/result/p4259_widescreen')
PREV = Path('tests/glm5/result/p4258_u7722')
CAND = [3133, 4620, 12920, 5659, 808, 3676, 8996, 10198, 12608, 10010]
ANCH = {'MI@1': 1.7937, 'FGAIN': 0.5468, 'FC4_MI': 2.6012,
        'FGAIN_FC4': 0.7501}
TOL = 0.02
FROZEN_WIDE = 0.2033
GATE_POS = 0.02
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def collect(gm, neutral, smoke):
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
    base = P52.GAIN3 + P52.COMP4
    base_vals = hh_nat0[:, base]
    arms = [('NAT', None, None, None, None),
            ('MI@1', top16g, rows(1.0 * mi), None, None),
            ('MI_RERUN', top16g, rows(1.0 * mi), None, None),
            ('FGAIN', top16g, rows(1.0 * mi), (P52.HH_LAYER, FG), None),
            ('FC4_MI', top16g, rows(1.0 * mi), (P52.HH_LAYER, FC4), None),
            ('FGAIN_FC4', top16g, rows(1.0 * mi),
             (P52.HH_LAYER, FG + FC4), None)]
    for u in CAND:
        grp = [(base + [u], np.concatenate(
            [base_vals, hh_nat0[:, [u]]], axis=1))]
        arms.append((f'FGAIN_FC4_{u}', top16g, rows(1.0 * mi),
                     (P52.HH_LAYER, grp), None))
    allu = base + CAND
    allvals = hh_nat0[:, allu]
    arms.append(('FGAIN_FC4_TCAND', top16g, rows(1.0 * mi),
                 (P52.HH_LAYER, [(allu, allvals)]), None))
    raw = {}
    for name, kidx, orows, fz, hc in arms:
        loss = P52.core4(gm, neutral, P52.KO_LAYER, kidx, 36, orows,
                         fz_layer=fz[0] if fz else None,
                         fz_groups=fz[1] if fz else None, head_cut=hc)
        raw[name] = loss
        print(f'A {name}: CE={loss:.4f} ({time.time() - T0:.0f}s)',
              flush=True)
    caps = {}
    for name, kidx, orows, fz in [
            ('NAT', None, None, None),
            ('MI', top16g, rows(1.0 * mi), None),
            ('FGAIN_FC4', top16g, rows(1.0 * mi), FG + FC4),
            ('FGAIN_FC4_TCAND', top16g, rows(1.0 * mi),
             [(allu, allvals)])]:
        caps[name] = P52.core4(gm, neutral, P52.KO_LAYER, kidx, 36, orows,
                               fz_layer=P52.HH_LAYER if fz else None,
                               fz_groups=fz, capture=True)
        print(f'C {name}: {caps[name].shape} '
              f'({time.time() - T0:.0f}s)', flush=True)
    meta = dict(inj_norm=round(float(np.linalg.norm(mi, axis=1).mean()), 1),
                top16g=top16g, n_mat=len(neutral), CAND=CAND)
    return raw, caps, meta


def verdict(raw):
    d = {a: round(raw[a] - raw['NAT'], 4) for a in raw}
    rep = dict(anchors={}, gates={}, d=d, raw=raw)
    ok = True
    g0 = float(abs(raw['MI@1'] - raw['MI_RERUN']))
    rep['anchors']['ga0_dev'] = g0
    ok &= (g0 == 0.0)
    for k, v in ANCH.items():
        dev = abs(d[k] - v)
        rep['anchors'][k] = dict(d=d[k], anch=v, dev=round(dev, 4))
        ok &= (dev < TOL)
    rep['ga_pass'] = bool(ok)
    dFG4 = d['FGAIN_FC4']
    deltas = {u: round(d[f'FGAIN_FC4_{u}'] - dFG4, 4) for u in CAND}
    n_pos = sum(1 for v in deltas.values() if v >= GATE_POS)
    d_all = round(d['FGAIN_FC4_TCAND'] - dFG4, 4)
    ssum = round(sum(deltas.values()), 4)
    addgap = round(abs(d_all - ssum), 4)
    closed = round(d_all / FROZEN_WIDE, 4)
    rep['gates'] = dict(deltas=deltas, n_pos=n_pos, d_all=d_all,
                        sum_deltas=ssum, addgap=addgap,
                        closed_frac=closed, frozen=FROZEN_WIDE)
    if not ok:
        rep['verdict'] = 'ANCHOR_FAIL'
    elif n_pos >= 1 and d_all >= 0.10:
        rep['verdict'] = 'WIDEBAND_ATTRIBUTED_RANK4_20'
    elif n_pos >= 1 and d_all >= 0.05:
        rep['verdict'] = 'WIDEBAND_PARTIAL_RANK4_20'
    else:
        rep['verdict'] = 'WIDEBAND_NOT_IN_SPECTRUM_HEAD'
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
        raw, caps, meta = collect(gm, neutral, smoke)
    finally:
        del gm
        import torch
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / 'captures.npz', **caps)
    (OUT / f'raw_{stage}.json').write_text(
        json.dumps(dict(raw=raw, meta=meta), ensure_ascii=False, indent=1),
        encoding='utf-8')
    print('raw saved', flush=True)
    if smoke:
        print('smoke done (no verdict)', flush=True)
        return
    z = np.load(PREV / 'captures.npz')
    bit = {k: float(np.abs(caps[k] - z[k]).max()) for k in ('NAT', 'MI')}
    print('capture bit-identity:', bit, flush=True)
    rep = verdict(raw)
    rep['meta'] = meta
    rep['anchors']['capture_bit'] = bit
    if any(v != 0.0 for v in bit.values()):
        rep['verdict'] = 'ANCHOR_FAIL'
        rep['ga_pass'] = False
    rep['frozen'] = dict(script=Path(__file__).name)
    rep['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', rep['verdict'], flush=True)
    print(json.dumps(rep['gates'], ensure_ascii=False), flush=True)


def run_selftest():
    assert set(CAND).isdisjoint(P52.GAIN3 + P52.COMP4 + [7722, 62, 1799]), \
        'trap-B prior'
    # trap-A: candidate deviations reproduce on P4258 captures (real anchor)
    z = np.load(PREV / 'captures.npz')
    dev = np.abs(z['MI'].astype(np.float64)
                 - z['NAT'].astype(np.float64)).mean(axis=0)
    order = np.argsort(-dev)
    for r_expect, u, v_expect in [(10, 3133, 63.7), (11, 4620, 58.1),
                                  (14, 808, 50.4), (20, 10010, 38.7)]:
        r = int(np.where(order == u)[0][0]) + 1
        assert r == r_expect and abs(float(dev[u]) - v_expect) <= 0.1, \
            f'trap-A {u} rank {r} dev {dev[u]}'
    print('trap-A spectrum anchors PASS')
    # trap-C: verdict branches
    toy = dict(NAT=4.0, **{'MI@1': 5.7937, 'MI_RERUN': 5.7937},
               FGAIN=4.5468, FC4_MI=6.6012, FGAIN_FC4=4.7501)
    for u in CAND:
        toy[f'FGAIN_FC4_{u}'] = 4.7702         # delta +0.0201 each
    toy['FGAIN_FC4_TCAND'] = 4.95              # d_all = 0.20
    r = verdict(toy)
    assert r['ga_pass'] and r['gates']['n_pos'] == 10
    assert r['verdict'] == 'WIDEBAND_ATTRIBUTED_RANK4_20', r['verdict']
    toy2 = dict(toy, FGAIN_FC4_TCAND=4.78)     # d_all = 0.03
    r2 = verdict(toy2)
    assert r2['verdict'] == 'WIDEBAND_NOT_IN_SPECTRUM_HEAD', r2['verdict']
    toy3 = dict(toy, FGAIN_FC4_TCAND=4.82)     # d_all = 0.07
    r3 = verdict(toy3)
    assert r3['verdict'] == 'WIDEBAND_PARTIAL_RANK4_20', r3['verdict']
    toy4 = dict(toy, **{f'FGAIN_FC4_{u}': 4.76 for u in CAND},
                FGAIN_FC4_TCAND=4.78)
    # deltas +0.01 < gate -> n_pos=0 -> NOT_IN_SPECTRUM_HEAD
    r4 = verdict(toy4)
    assert r4['verdict'] == 'WIDEBAND_NOT_IN_SPECTRUM_HEAD'
    assert r4['gates']['n_pos'] == 0
    toy5 = dict(toy, **{'MI@1': 5.90, 'MI_RERUN': 5.90})
    assert verdict(toy5)['verdict'] == 'ANCHOR_FAIL'
    print('trap-C verdict branches PASS')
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
        print('usage: p4259_widescreen.py [selftest|smoke|main]')
