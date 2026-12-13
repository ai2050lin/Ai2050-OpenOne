"""P4052 skeleton->behavior conversion: op axis component vs behavioral
class competition (4036 margins). Zero GPU.

Stages: selftest | smoke | main
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC36 = ROOT / 'tests/glm5/result/p4036_behavsteer'
SRC50 = ROOT / 'tests/glm5/result/p4050_framegeom'
RES = ROOT / 'tests/glm5/result/p4052_convert'
DEEP = list(range(30, 40))
SEED = 4052
N_PERM = 10000


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_inputs():
    m24 = json.loads((SRC24 / 'materials.json').read_text(encoding='utf-8'))
    keys24 = sorted(m24['sentences'].keys())
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    i24 = {k: i for i, k in enumerate(keys24)}
    e2c = {p['e']: p['c'] for p in m24['pairs']}
    ents = sorted(e2c)
    classes = sorted(set(e2c.values()))
    # behavioral margins from 4036
    rep = json.loads((SRC36 / 'report_main.json').read_text(
        encoding='utf-8'))
    pe = rep['mode_c_dd_per_entity']
    comp = {}   # dose -> per-entity competition
    for d in ['0.5', '1.0', '2.0']:
        same = np.asarray(pe['same'][d], dtype=np.float64)
        other = np.asarray(pe['other'][d], dtype=np.float64)
        comp[d] = same - other
    return m24, keys24, st24, i24, ents, classes, e2c, comp


def axis24_at(h, i24, e2c, classes):
    """4047-口径 class op matrix -> SVD Vt[0], for one layer h (n,H)."""
    mu = h.mean(axis=0)
    hr = h - mu
    rows = []
    for c in classes:
        es = [e for e in sorted(e2c) if e2c[e] == c]
        isa = [i24[f'Q0ISA|{e}'] for e in es]
        base = [i24[f'Q0BASE|{e}'] for e in es]
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    _, _, Vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    return Vt[0].astype(np.float64)


def ops_entities(st24, i24, ents, layers):
    """per-entity op (mu-removed ISA-BASE) per layer -> {e: {L: vec}}"""
    out = {}
    for L in layers:
        h = np.asarray(st24[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        for e in ents:
            d = hr[i24[f'Q0ISA|{e}']] - hr[i24[f'Q0BASE|{e}']]
            out.setdefault(e, {})[L] = d
    return out


def spearman_perm(x, y, rng, n_perm=N_PERM):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    cnt = 0
    for _ in range(n_perm):
        ry2 = ry[rng.permutation(n)]
        r = np.corrcoef(rx, ry2)[0, 1]
        if abs(r) >= abs(rho) - 1e-12:
            cnt += 1
    return rho, (cnt + 1) / (n_perm + 1)


def main_gates(rep, log):
    g = rep['gates']
    verdict = rep['verdict']


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    m24, keys24, st24, i24, ents, classes, e2c, comp = load_inputs()
    nL = st24.shape[0]

    # axis per deep layer (4047 口径)
    axes = {L: axis24_at(np.asarray(st24[L], dtype=np.float64),
                         i24, e2c, classes) for L in DEEP}

    # per-entity ops
    ops = ops_entities(st24, i24, ents, DEEP)

    # per-entity features aggregated over deep band (median over L)
    feat = {}
    for e in ents:
        u_vals, perp_vals, norms = [], [], []
        for L in DEEP:
            d = ops[e][L]
            u = axes[L]
            uc = float(np.dot(d, u))
            perp = d - uc * u
            u_vals.append(abs(uc) / (np.linalg.norm(d) + 1e-12))
            perp_vals.append(np.linalg.norm(perp) / (np.linalg.norm(d)
                                                     + 1e-12))
            norms.append(np.linalg.norm(d))
            # signed version too
        feat[e] = {
            'u_frac': float(np.median(u_vals)),
            'perp_frac': float(np.median(perp_vals)),
            'u_signed_frac': float(np.median(
                [float(np.dot(ops[e][L], axes[L])) /
                 (np.linalg.norm(ops[e][L]) + 1e-12) for L in DEEP])),
        }

    # signed axis component: sign of op·u relative to class-op majority
    # (per-entity ops may have arbitrary sign vs class op; use signed raw)
    res = {'meta': {'phase': 4052, 'n_entities': len(ents),
                    'deep_band': DEEP, 'n_perm': N_PERM,
                    'seed': SEED}}
    rng = np.random.default_rng(SEED)
    gates = {}

    u_vec = [feat[e]['u_frac'] for e in ents]
    us_vec = [feat[e]['u_signed_frac'] for e in ents]
    pp_vec = [feat[e]['perp_frac'] for e in ents]

    for d in ['1.0', '0.5', '2.0']:
        beh = [comp[d][ents.index(e)] for e in ents]
        rho_u, p_u = spearman_perm(u_vec, beh, rng)
        rho_us, p_us = spearman_perm(us_vec, beh, rng)
        rho_p, p_p = spearman_perm(pp_vec, beh, rng)
        res[f'entity_dose{d}'] = {
            'rho_u_abs': round(rho_u, 4), 'p_u': round(p_u, 5),
            'rho_u_signed': round(rho_us, 4), 'p_us': round(p_us, 5),
            'rho_perp': round(rho_p, 4), 'p_perp': round(p_p, 5)}
        log(f'dose{d}: |rho_u|={rho_u:.3f} (p={p_u:.4f}) '
            f'signed={rho_us:.3f} perp={rho_p:.3f} (p={p_p:.4f})')

    # class-level secondary (n=12, entity means)
    beh10 = np.asarray([comp['1.0'][ents.index(e)] for e in ents])
    cu, cp = [], []
    for c in classes:
        es = [e for e in ents if e2c[e] == c]
        cu.append(float(np.mean([feat[e]['u_frac'] for e in es])))
        cp.append(float(np.mean([comp['1.0'][ents.index(e)]
                                 for e in es])))
    rho_cls, p_cls = spearman_perm(cu, cp, rng)
    res['class_dose1.0'] = {'rho_u': round(rho_cls, 4),
                            'p': round(p_cls, 5)}
    log(f'class-level: rho={rho_cls:.3f} p={p_cls:.4f}')

    # gates on primary: dose 1.0 entity-level
    pr = res['entity_dose1.0']
    g_c1 = bool(abs(pr['rho_u_abs']) >= 0.40 and pr['p_u'] < 0.05)
    du, dp = abs(pr['rho_u_abs']), abs(pr['rho_perp'])
    if du >= dp + 0.15:
        spec = 'AXIS'
    elif dp >= du + 0.15:
        spec = 'PERP'
    else:
        spec = 'NONE'
    g_c2 = spec in ('AXIS', 'PERP')
    g_c3 = bool(pr['rho_u_signed'] > 0)
    if g_c1 and spec == 'AXIS':
        verdict = 'CONVERSION_AXIS'
    elif g_c1 and spec == 'PERP':
        verdict = 'CONVERSION_PERP'
    elif g_c1:
        verdict = 'CONVERSION_UNSPECIFIED'
    else:
        verdict = 'CONVERSION_NONE'
    gates = {'G-C1': g_c1, 'G-C2': g_c2, 'G-C2_side': spec,
             'G-C3': g_c3}
    res['gates'] = gates
    res['verdict'] = verdict
    res['feat'] = {e: feat[e] for e in ents}
    res['elapsed_s'] = round(time.time() - t0, 1)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict} gates={gates} elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)

    # trap 1: planted spearman recovery
    n = 36
    x = rng.normal(size=n)
    y = 0.6 * x + 0.8 * rng.normal(size=n)
    rho, p = spearman_perm(x, y, rng, n_perm=2000)
    assert rho > 0.5 and p < 0.05, f'trap1 fail rho={rho} p={p}'
    # anti-correlation case
    y2 = -0.6 * x + 0.8 * rng.normal(size=n)
    rho2, p2 = spearman_perm(x, y2, rng, n_perm=2000)
    assert rho2 < -0.5 and p2 < 0.05, f'trap1b fail rho={rho2}'
    log('trap1 planted spearman PASS')

    # trap 2: axis recompute consistency vs P4050 frozen report
    m24, keys24, st24, i24, ents, classes, e2c, comp = load_inputs()
    ax = axis24_at(np.asarray(st24[35], dtype=np.float64), i24, e2c,
                   classes)
    rep50 = json.loads((SRC50 / 'report_main.json').read_text(
        encoding='utf-8'))
    if 'axis24_L35' in rep50:
        ref = np.asarray(rep50['axis24_L35'], dtype=np.float64)
        c = abs(cos(ax, ref))
        assert c > 1 - 1e-6, f'trap2 fail cos={c}'
        log('trap2 axis consistency vs 4050 PASS')
    else:
        # internal consistency: recompute twice with shuffled class order
        cls2 = list(reversed(classes))
        ax2 = axis24_at(np.asarray(st24[35], dtype=np.float64), i24,
                        e2c, cls2)
        c = abs(cos(ax, ax2))
        assert c > 1 - 1e-6, f'trap2 fail cos={c}'
        log('trap2 axis order-invariance PASS')

    # trap 3: decomposition exactness
    ops = ops_entities(st24, i24, ents[:3], [35])
    for e in ents[:3]:
        d = ops[e][35]
        u = axis24_at(np.asarray(st24[35], dtype=np.float64), i24, e2c,
                      classes)
        uc = np.dot(d, u)
        perp = d - uc * u
        err = abs(uc ** 2 + np.linalg.norm(perp) ** 2
                  - np.linalg.norm(d) ** 2) / (np.linalg.norm(d) ** 2
                                               + 1e-12)
        assert err < 1e-6, f'trap3 fail err={err}'
    log('trap3 decomposition exactness PASS')

    # trap 4: shuffled behavior kills correlation
    beh = np.asarray([comp['1.0'][ents.index(e)] for e in ents])
    feat_x = rng.normal(size=len(ents))
    rho0, _ = spearman_perm(feat_x, beh, rng, n_perm=2000)
    cnt = 0
    for _ in range(200):
        rho_s, _ = spearman_perm(feat_x, rng.permutation(beh), rng,
                                 n_perm=50)
        if abs(rho_s) >= 0.4:
            cnt += 1
    assert cnt <= 40, f'trap4 fail shuffled |rho|>=0.4 too often {cnt}'
    log('trap4 shuffle-null PASS')

    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    m24, keys24, st24, i24, ents, classes, e2c, comp = load_inputs()
    assert len(ents) == 36 and len(classes) == 12
    ax = axis24_at(np.asarray(st24[35], dtype=np.float64), i24, e2c,
                   classes)
    assert abs(np.linalg.norm(ax) - 1) < 1e-6
    ops = ops_entities(st24, i24, ents[:5], [30, 35, 39])
    assert all(np.isfinite(ops[e][L]).all()
               for e in ents[:5] for L in [30, 35, 39])
    for d in ['0.5', '1.0', '2.0']:
        assert len(comp[d]) == 36 and np.isfinite(comp[d]).all()
    log('smoke PASS')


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
