"""P4074 shared component of entity ops vs skeleton axis (zero GPU).
P4070 found r_out~0.28 across classes in entity-level ISA-BASE ops.
Is the shared component the skeleton axis itself (P4053 frozen u34),
and does removing it kill cross-class sharing while class structure
survives?

Stages: selftest | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/glm5')]
RES = ROOT / 'tests/glm5/result/p4074_sharedcomp'
ST24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SEED = 4074
MAIN_L = 34
A_RIN = 0.8586
A_ROUT = 0.2867


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load():
    m = json.loads((ST24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(ST24 / 'states_all_layers.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    return st, idx, keys, m


def entity_ops(st24, idx, es, L=MAIN_L):
    h = np.asarray(st24[L], dtype=np.float64)
    O = np.stack([h[idx[f'Q0ISA|{e}']] - h[idx[f'Q0BASE|{e}']]
                  for e in es])
    return O


def pair_cos(O, e2c, es):
    On = O / np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-12)
    rin, rout = [], []
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            c = float(On[i] @ On[j])
            (rin if e2c[es[i]] == e2c[es[j]] else rout).append(c)
    return float(np.mean(rin)), float(np.mean(rout)), On


def pc1_of(On):
    _, s, Vt = np.linalg.svd(On, full_matrices=False)
    return Vt[0], float(s[0] ** 2 / (s ** 2).sum())


def remove_dir(On, p):
    R = On - np.outer(On @ p, p)
    return R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True),
                          1e-12)


def analyze_L(st24, idx, e2c, es, ce, classes, u34, L, rng):
    O = entity_ops(st24, idx, es, L)
    rin, rout, On = pair_cos(O, e2c, es)
    p1, vf = pc1_of(On)
    m = On.mean(axis=0)
    m /= np.linalg.norm(m)
    align_pc1 = abs(cos(p1, u34))
    align_mean = abs(cos(m, u34))
    align_pc1_mean = abs(cos(p1, m))
    # removal tests
    rin_r, rout_r, _ = pair_cos(remove_dir(On, p1), e2c, es)
    rin_m, rout_m, _ = pair_cos(remove_dir(On, m), e2c, es)
    # LOCO stability of PC1
    loco = []
    for c_out in classes:
        keep = [i for i in range(len(es)) if e2c[es[i]] != c_out]
        p1_k, _ = pc1_of(On[keep])
        loco.append(abs(cos(p1_k, p1)))
    return dict(r_in=rin, r_out=rout, var_frac=vf,
                align_pc1=align_pc1, align_mean=align_mean,
                align_pc1_mean=align_pc1_mean,
                rin_noP1=rin_r, rout_noP1=rout_r,
                rin_noMean=rin_m, rout_noMean=rout_m,
                loco_med=float(np.median(loco)))


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H, nC, nE = 128, 12, 3
    classes = [f'c{i}' for i in range(nC)]
    es = [f'e{i}' for i in range(nC * nE)]
    e2c = {es[i]: classes[i // nE] for i in range(len(es))}
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    O = []
    for c in classes:
        g = rng.standard_normal(H)
        g /= np.linalg.norm(g)
        g = g - (g @ u) * u + 0.85 * u     # class dir mostly on u
        for k in range(nE):
            o = 6.0 * g + 0.15 * rng.standard_normal(H)
            O.append(o)
    O = np.stack(O)
    # anchors: P4070 recipe identity on synthetic (r_in high, r_out pos)
    rin, rout, On = pair_cos(O, e2c, es)
    assert rin > 0.8 and rout > 0.2, f'trap1 pairs rin={rin} rout={rout}'
    p1, vf = pc1_of(On)
    assert abs(cos(p1, u)) > 0.9, f'trap1 pc1 align {cos(p1, u)}'
    assert vf > 0.4, f'trap1 var frac {vf}'
    rin_r, rout_r, _ = pair_cos(remove_dir(On, p1), e2c, es)
    assert rout_r < 0.1 and rin_r > 0.5, \
        f'trap1 removal rout={rout_r} rin={rin_r}'
    log(f'trap1 synthetic PASS (align={abs(cos(p1, u)):.3f} '
        f'vf={vf:.2f} rout {rout:.2f}->{rout_r:.3f} '
        f'rin {rin:.2f}->{rin_r:.2f})')
    log('selftest ALL PASS (trap-A/B = main-stage anchors)')


def run_main():
    log('main begin (zero GPU)')
    P70, st24, idx24, keys24, m24 = (None, *load())
    m20 = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                      'materials.json').read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in es if e2c[e] == c) for c in classes}
    import p4053_causaxis as P53
    u34, _ = P53.load_axis()
    assert abs(np.linalg.norm(u34) - 1) < 1e-8, 'trap-B axis norm'

    # trap-A anchors at L34
    r = analyze_L(st24, idx24, e2c, es, ce, classes, u34, MAIN_L, None)
    assert abs(r['r_in'] - A_RIN) < 1e-3, f"trap-A r_in {r['r_in']}"
    assert abs(r['r_out'] - A_ROUT) < 1e-3, f"trap-A r_out {r['r_out']}"
    log('trap-A P4070 anchors PASS '
        f"(r_in={r['r_in']:.4f} r_out={r['r_out']:.4f})")
    log(f"L34: PC1~u34 |cos|={r['align_pc1']:.4f} "
        f"mean~u34={r['align_mean']:.4f} PC1~mean={r['align_pc1_mean']:.4f} "
        f"var_frac={r['var_frac']:.3f}")
    log(f"L34 removal: noP1 rin={r['rin_noP1']:.3f} "
        f"rout={r['rout_noP1']:.3f}; noMean rin={r['rin_noMean']:.3f} "
        f"rout={r['rout_noMean']:.3f}; PC1 LOCO med={r['loco_med']:.3f}")

    band = {}
    for L in range(20, 39):
        rr = analyze_L(st24, idx24, e2c, es, ce, classes, u34, L, None)
        band[L] = rr
    stable = sum(1 for L in band if band[L]['align_pc1'] >= 0.6) / len(band)
    log(f'band |cos(PC1,u34)|: ' +
        ' '.join(f'L{L}:{band[L]["align_pc1"]:.2f}' for L in
                 sorted(band)[::3]))
    g_r1 = r['align_pc1'] >= 0.6
    g_r2 = r['rout_noP1'] <= 0.10 and r['rin_noP1'] >= 0.7
    g_r3 = r['var_frac'] >= 0.4
    g_r4 = stable >= 0.8
    verdict = (f'{"ALIGNED" if g_r1 else "UNALIGNED"}'
               f'|{"PC1_EXPLAINS_CROSS" if g_r2 else "CROSS_RESIDUAL"}'
               f'|{"DOMINANT" if g_r3 else "NONDOM"}'
               f'|{"BAND_STABLE" if g_r4 else "BAND_UNSTABLE"}')
    res = {'meta': {'phase': 4074, 'layer': MAIN_L, 'n_entities': len(es)},
           'L34': {k: round(v, 4) for k, v in r.items()},
           'band_align': {str(L): round(band[L]['align_pc1'], 4)
                          for L in band},
           'band_var_frac': {str(L): round(band[L]['var_frac'], 4)
                             for L in band},
           'band_stable_frac': round(stable, 3),
           'gates': {'G_R1_aligned': g_r1, 'G_R2_pc1_explains': g_r2,
                     'G_R3_dominant': g_r3, 'G_R4_band_stable': g_r4},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'gates: {res["gates"]}')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
