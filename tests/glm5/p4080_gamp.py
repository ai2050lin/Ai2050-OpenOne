"""P4080 gemma amplitude law cross-layer closure (scale profile at
L29/L33, joining P4077's L31; n=3). GPU ~5 min, reuses the frozen
P4077 pipeline end to end.

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
import p4077_gemmascale as P77       # noqa: E402

RES = ROOT / 'tests/glm5/result/p4080_gamp'
SRC77 = ROOT / 'tests/glm5/result/p4077_gemmascale'
LAYERS = (29, 33)
DOSE = 0.4
PERP33_ANCHOR = -7.3074       # P4077 frozen perp@0.4@L33
A0_ANCHOR = -1.8731522493892245   # P4077 frozen A0 margin mean (exact)
SEED = 4080


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    log('selftest begin')
    r77 = json.loads((SRC77 / 'report_main.json').read_text(
        encoding='utf-8'))
    assert abs(r77['A0_margin_mean'] - A0_ANCHOR) < 1e-6, \
        'P4077 A0 anchor readback fail'
    assert abs(r77['secondary']['perp@0.4@L33']['mean']
               - PERP33_ANCHOR) < 1e-3, 'P4077 L33 perp anchor readback fail'
    gapz = r77['gap']['band28_33']
    assert abs(gapz['33'] - (-2.1755)) < 0.01, 'gap z33 readback fail'
    log('selftest PASS (P4077 frozen report readback: A0, perp@0.4@L33, '
        'gap z33)')
    # synthetic sanity of the paired-scale ratio machinery (numpy)
    rng = np.random.default_rng(SEED)
    h = rng.standard_normal(64)
    c = 0.7
    assert abs(np.linalg.norm(c * h) / np.linalg.norm(h) - c) < 1e-4
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (3 entities, L33 pair)')
    _, _, es = P77.cloze_rows()
    model = P77.load_engine()
    pm, es_rows = P77.build_prompts(model, entities=set(es[:3]))
    L0, _ = P77.run_arm(model, pm, 'none', None, 0.0, 33)
    mb = P77.cloze_margins(L0, es_rows, None)
    assert np.isfinite(mb).all()
    u_full, _ = P77.compute_axes(P77.load_inputs())
    u = np.asarray(u_full[33], dtype=np.float64)
    u /= np.linalg.norm(u)
    Lp, rho = P77.run_arm(model, pm, 'perp', u, DOSE, 33)
    c = float(np.mean(rho))
    Ls, rhos = P77.run_arm(model, pm, 'scale', None, c, 33)
    assert abs(float(np.mean(rhos)) - c) < 1e-4, 'scale ratio mismatch'
    model.close()
    log(f'smoke OK (c={c:.4f})')


def run_main():
    t0 = time.time()
    log('main begin (gemma, layers 29/33)')
    model = P77.load_engine()
    pm, es_rows = P77.build_prompts(model)
    u_full, _ = P77.compute_axes(P77.load_inputs())

    L0, _ = P77.run_arm(model, pm, 'none', None, 0.0, 31)
    mb = P77.cloze_margins(L0, es_rows, None)
    a0 = float(np.mean(mb))
    assert abs(a0 - A0_ANCHOR) < 1e-6, f'A0 anchor {a0} vs {A0_ANCHOR}'
    log(f'A0 anchor PASS ({a0:.6f})')

    arms = {}
    for L in LAYERS:
        u = np.asarray(u_full[L], dtype=np.float64)
        u /= np.linalg.norm(u)
        Lp, rho = P77.run_arm(model, pm, 'perp', u, DOSE, L)
        mp = P77.cloze_margins(Lp, es_rows, None)
        dm_p = float(np.mean(mp - mb))
        c = float(np.mean(rho))
        Ls, rhos = P77.run_arm(model, pm, 'scale', None, c, L)
        assert abs(float(np.mean(rhos)) - c) < 1e-4
        ms = P77.cloze_margins(Ls, es_rows, None)
        dm_s = float(np.mean(ms - mb))
        arms[L] = {'perp_dm': dm_p, 'scale_dm': dm_s, 'c': c}
        log(f'L{L}: perp dm={dm_p:+.4f} scale dm={dm_s:+.4f} (c={c:.4f}) '
            f'elapsed={time.time() - t0:.0f}s')
        if L == 33:
            assert abs(dm_p - PERP33_ANCHOR) < 0.01, \
                f'L33 perp anchor {dm_p} vs {PERP33_ANCHOR}'
            log('perp@0.4@L33 cross-anchor PASS (P4077 frozen)')
    model.close()

    # join P4077 L31 arm
    r77 = json.loads((SRC77 / 'report_main.json').read_text(
        encoding='utf-8'))
    gapz = r77['gap']['band28_33']
    prof = {29: {'gap_abs': abs(gapz['29']), 'scale_dm': arms[29]['scale_dm'],
                 'perp_dm': arms[29]['perp_dm']},
            31: {'gap_abs': abs(gapz['31']),
                 'scale_dm': r77['arms']['scale@c@L31']['mean'],
                 'perp_dm': r77['arms'][f'perp@0.4@L31']['mean']},
            33: {'gap_abs': abs(gapz['33']), 'scale_dm': arms[33]['scale_dm'],
                 'perp_dm': arms[33]['perp_dm']}}
    layers_sorted_gap = sorted(prof, key=lambda L: -prof[L]['gap_abs'])
    layers_sorted_scale = sorted(prof, key=lambda L: prof[L]['scale_dm'])
    g_amp = layers_sorted_gap == layers_sorted_scale
    log(f'|gap| order: {layers_sorted_gap}; scale-dm order (most negative '
        f'first): {layers_sorted_scale}; G-AMP conformal={g_amp}')

    verdict = ('AMP_LAW_CONFORMAL' if g_amp else 'AMP_LAW_DEVIATION')
    report = {'meta': {'phase': 4080, 'model': 'gemma-3-4b-it',
                       'layers': [29, 31, 33], 'A0': a0,
                       'gates': {'G_ANCH': True, 'G_AMP': g_amp}},
              'profile': prof, 'arms_new': arms,
              'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(report, indent=1), encoding='utf-8')
    log(f'verdict={verdict} elapsed={time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
