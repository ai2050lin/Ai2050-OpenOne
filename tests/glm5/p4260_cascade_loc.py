"""P4260: carrier profile + cascade localization (5659/3676/7722).

Closes two P4259/P4258 targets in one phase with 2 new captures:
(a) weight profile (P3988 caliber) of 5659/3676 broadband carrier
    candidates; (b) cascade position via KO16-only / FGAIN captures:
    is the deviation of 5659/3676 (compensatory sign) and 7722 (injury
    echo) downstream of GAIN3 or driven by the injection itself?
Protocol verbatim p4252_t6_cascade. Anchors: NAT/MI capture
bit-identity vs p4258 npz (same day).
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
import p4258_u7722 as P58                                      # noqa: E402

OUT = Path('tests/glm5/result/p4260_cascade_loc')
PREV = Path('tests/glm5/result/p4258_u7722')
PROBE = [5659, 3676, 7722, 7361, 4131, 10010]
T0 = 0.0


def rows(a):
    return [np.asarray(x) for x in a]


def dev_of(caps_a, caps_b, units=PROBE):
    """mean|a-b| per probe unit."""
    dev = np.abs(caps_a.astype(np.float64)
                 - caps_b.astype(np.float64)).mean(axis=0)
    return {int(u): round(float(dev[u]), 1) for u in units}


def collect_caps(gm, neutral):
    mat_iso = p6x.true_material(p6cA, gm, False)['iso']
    eo = energy_order(gm, mat_iso, 8833)
    top16g = [int(x) for x in eo[:16]]
    enc = [gm.tok.encode(s, add_special_tokens=False) for s in neutral]
    gnat = pos0_states3(gm, enc, len(gm.layers))
    gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=P52.KO_LAYER,
                       ko_idx=top16g)
    mi = -(gnat['out'][36] - gko['out'][36]).astype(np.float64)
    hh = P52.core4(gm, neutral, P52.KO_LAYER, None, 36, None, capture=True)
    FG = [(P52.GAIN3, hh[:, P52.GAIN3])]
    caps = {}
    for name, kidx, orows, fz in [
            ('NAT', None, None, None),
            ('MI', top16g, rows(1.0 * mi), None),
            ('KO16_only', top16g, None, None),
            ('FGAIN', top16g, rows(1.0 * mi), (P52.HH_LAYER, FG))]:
        caps[name] = P52.core4(gm, neutral, P52.KO_LAYER, kidx, 36, orows,
                               fz_layer=fz[0] if fz else None,
                               fz_groups=fz[1] if fz else None,
                               capture=True)
        print(f'C {name}: {caps[name].shape} '
              f'({time.time() - T0:.0f}s)', flush=True)
    return caps


def verdict(caps):
    z = np.load(PREV / 'captures.npz')
    bit = {k: float(np.abs(caps[k] - z[k]).max()) for k in ('NAT', 'MI')}
    rep = dict(anchors={'capture_bit': bit}, gates={})
    if any(v != 0.0 for v in bit.values()):
        rep['verdict'] = 'ANCHOR_FAIL'
        return rep
    # G-A2: GAIN3 injury deviation under KO16-only
    ko_dev = dev_of(caps['KO16_only'], caps['NAT'])
    rep['gates']['ko16_dev'] = ko_dev
    g_a2 = ko_dev[4131] > 100
    rep['gates']['G_A2_gain3_sanity'] = bool(g_a2)
    # cascade ratios: dev(FGAIN)/dev(MI)
    mi_dev = dev_of(caps['MI'], caps['NAT'])
    fg_dev = dev_of(caps['FGAIN'], caps['NAT'])
    ratios = {}
    for u in PROBE:
        base = max(mi_dev[u], 1e-9)
        ratios[u] = round(fg_dev[u] / base, 3)
    rep['gates']['mi_dev'] = mi_dev
    rep['gates']['fgain_dev'] = fg_dev
    rep['gates']['cascade_ratio'] = ratios
    d5659 = ratios[5659] < 0.5
    d3676 = ratios[3676] < 0.5
    d7722 = ratios[7722] < 0.5
    rep['gates']['G_C1_5659'] = ('CASCADE_COUPLED' if d5659
                                 else 'INDEPENDENT_RESPONDER')
    rep['gates']['G_C1_3676'] = ('CASCADE_COUPLED' if d3676
                                 else 'INDEPENDENT_RESPONDER')
    rep['gates']['G_C2_7722'] = ('ECHO_GAIN3_DOWNSTREAM' if d7722
                                 else 'ECHO_INJECTION_DRIVEN')
    rep['verdict'] = (f"5659_{rep['gates']['G_C1_5659']}|"
                      f"3676_{rep['gates']['G_C1_3676']}|"
                      f"7722_{rep['gates']['G_C2_7722']}")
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
        caps = collect_caps(gm, neutral)
        prof = {}
        if not smoke:
            for u in [5659, 3676, 7361, 4131, 7722]:
                p = P58.unit_profile(gm, u)
                p['overlap_in'] = P58.overlap(p['wg_top'])
                p['overlap_out'] = P58.overlap(p['wd_top'])
                prof[u] = p
                print(f'P {u}: wg={p["wg_norm"]:.2f} wg_top={p["wg_top"]} '
                      f'wd_top={p["wd_top"]}', flush=True)
    finally:
        del gm
        import torch
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / 'captures.npz', **caps)
    (OUT / f'raw_{stage}.json').write_text(
        json.dumps(dict(prof=prof), ensure_ascii=False, indent=1),
        encoding='utf-8')
    print('raw saved', flush=True)
    if smoke:
        print('smoke done (no verdict)', flush=True)
        return
    rep = verdict(caps)
    rep['profile'] = prof
    rep['frozen'] = dict(script=Path(__file__).name)
    rep['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', rep['verdict'], flush=True)
    print(json.dumps(rep['gates'], ensure_ascii=False), flush=True)


def run_selftest():
    # trap-C priors
    assert 5659 != 3676 and 7722 not in (5659, 3676)
    assert set([5659, 3676]).isdisjoint(P52.GAIN3 + P52.COMP4)
    # trap-A: profile function reproduces P4258 reference units
    prev = json.loads((Path('tests/glm5/result/p4258_u7722')
                       / 'report_main.json').read_text(encoding='utf-8'))
    ref = prev['profile']
    assert 14 in ref['7361']['wg_top'], 'trap-A 7361 H14'
    assert ref['4131']['wg_top'][:4] == [30, 1, 19, 11], 'trap-A 4131'
    assert ref['7722']['wg_top'][:2] == [29, 23], 'trap-A 7722'
    print('trap-A profile reference PASS')
    # trap-B: dev ratio toy (explicit units list, avoid PROBE on toy)
    a = np.ones((4, 8))
    b = a.copy(); b[:, 3] += 5.0
    c = a.copy(); c[:, 3] += 1.0
    d = dev_of(b, a, units=[3])         # unit 3 -> 5.0
    d2 = dev_of(c, a, units=[3])        # unit 3 -> 1.0
    assert d[3] == 5.0 and d2[3] == 1.0
    ratio = d2[3] / max(d[3], 1e-9)
    assert abs(ratio - 0.2) < 1e-9 and ratio < 0.5
    print('trap-B dev ratio PASS')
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
        print('usage: p4260_cascade_loc.py [selftest|smoke|main]')
