"""P4261: pathway intervention 5659<->H30, 3676<->H11 (P3991 mirror).

P4260 found candidate compensators 5659/3676 whose gate rows read the
injury-readout head subspace (#30/#11). Causal test per P3991 G-J2:
zero the head at L37 under MI, measure shr = 1 - ||caps_cut - NAT|| /
||caps_MI - NAT|| on the unit's hh@38 column. P3991 precedent:
shr(7361;H14)=0.0222 = parameter correlation, not functional pathway.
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

OUT = Path('tests/glm5/result/p4261_pathway')
PREV = Path('tests/glm5/result/p4258_u7722')
ANCH_P3991_SHR = 0.0222
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def collect(gm, neutral):
    mat_iso = p6x.true_material(p6cA, gm, False)['iso']
    eo = energy_order(gm, mat_iso, 8833)
    top16g = [int(x) for x in eo[:16]]
    enc = [gm.tok.encode(s, add_special_tokens=False) for s in neutral]
    gnat = pos0_states3(gm, enc, len(gm.layers))
    gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=P52.KO_LAYER,
                       ko_idx=top16g)
    mi = -(gnat['out'][36] - gko['out'][36]).astype(np.float64)
    caps = {}
    for name, hc in [('MI', None), ('H30', [30]), ('H11', [11]),
                     ('H27', [27]), ('H14', [14])]:
        caps[name] = P52.core4(gm, neutral, P52.KO_LAYER, top16g, 36,
                               rows(1.0 * mi), capture=True,
                               head_cut=(P52.AMP_LAYER, hc) if hc else None)
        print(f'C {name} done ({time.time() - T0:.0f}s)', flush=True)
    return caps


def shr_of(caps, hh_nat, unit, arm):
    diff = caps[arm].astype(np.float64) - hh_nat
    base = caps['MI'].astype(np.float64) - hh_nat
    nb = float(np.linalg.norm(base[:, unit]))
    return (round(1 - float(np.linalg.norm(diff[:, unit])) / nb, 4)
            if nb > 1e-9 else None)


def verdict(caps, hh_nat):
    z = np.load(PREV / 'captures.npz')
    bit = float(np.abs(caps['MI'] - z['MI']).max())
    rep = dict(anchors={'mi_bit': bit}, gates={})
    if bit != 0.0:
        rep['verdict'] = 'ANCHOR_FAIL'
        return rep
    shr = {u: {a: shr_of(caps, hh_nat, u, a)
               for a in ('H30', 'H11', 'H27', 'H14')}
           for u in (5659, 3676, 7361)}
    rep['gates']['shr'] = shr
    calib = shr[7361]['H14']
    rep['anchors']['p3991_shr7361_H14'] = dict(val=calib,
                                               anch=ANCH_P3991_SHR,
                                               dev=round(abs(
        (calib or 0) - ANCH_P3991_SHR), 4))
    g_p1 = (shr[5659]['H30'] is not None and shr[5659]['H30'] >= 0.30
            and shr[5659]['H27'] is not None and shr[5659]['H27'] < 0.15)
    g_p2 = (shr[3676]['H11'] is not None and shr[3676]['H11'] >= 0.30
            and shr[3676]['H27'] is not None and shr[3676]['H27'] < 0.15)
    rep['gates']['G_P1_5659_H30'] = bool(g_p1)
    rep['gates']['G_P2_3676_H11'] = bool(g_p2)
    if g_p1 and g_p2:
        rep['verdict'] = 'PATHWAY_FUNCTIONAL_BOTH'
    elif g_p1 or g_p2:
        rep['verdict'] = 'PATHWAY_FUNCTIONAL_PARTIAL'
    else:
        rep['verdict'] = 'PATHWAY_PARAMETER_ONLY'
    return rep


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        caps = collect(gm, neutral)
    finally:
        del gm
        import torch
        torch.cuda.empty_cache()
    hh_nat = np.load(PREV / 'captures.npz')['NAT']
    np.savez_compressed(OUT / 'captures.npz', **caps)
    (OUT / 'raw_main.json').write_text(
        json.dumps(dict(n=len(neutral)), ensure_ascii=False, indent=1),
        encoding='utf-8')
    print('raw saved', flush=True)
    if smoke:
        print('smoke done (no verdict)', flush=True)
        return
    rep = verdict(caps, hh_nat)
    rep['frozen'] = dict(script=Path(__file__).name)
    rep['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', rep['verdict'], flush=True)
    print(json.dumps(rep['gates'], ensure_ascii=False), flush=True)


def run_selftest():
    # trap-B: control head 27 not in any top list of probe units
    tops5659 = {30, 25, 6, 16, 22, 7, 24, 11, 31, 18, 2}
    tops3676 = {2, 28, 25, 11, 12, 30, 17, 0, 23, 18}
    assert 27 not in tops5659 and 27 not in tops3676, 'trap-B control'
    # trap-A: shr toy
    caps = {'MI': np.zeros((2, 16)), 'X': np.zeros((2, 16))}
    caps['MI'][:, 5] = 3.0
    caps['X'][:, 5] = 1.5
    s = shr_of(caps, np.zeros((2, 16)), 5, 'X')
    assert abs(s - 0.5) < 1e-9, f'trap-A shr {s}'
    print('trap-A shr PASS')
    # trap-C: P3991 calibration constant
    assert ANCH_P3991_SHR == 0.0222
    print('trap-C calibration PASS')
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
        print('usage: p4261_pathway.py [selftest|smoke|main]')
