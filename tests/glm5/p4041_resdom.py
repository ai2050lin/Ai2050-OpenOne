# -*- coding: utf-8 -*-
"""P4041: closure-condition mechanism candidate -- residual-domain class
operator magnitude / direction stability vs INV1 (zero GPU).

Data: p4023_xmodel_frame states (4020 materials, 216 sentences, all layers)
      x p4030_chain per-class INV1 (12 classes).
Quantities: op_{c,t} in residual domain (mu removed), alpha_resid, stab.
Gates: G-Z1 magnitude, G-Z2 stability, G-Z3 raw-vs-residual control.
"""
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4041_resdom'
INJECT = {'qwen14': 34, 'gemma4': 29}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / (denom + 1e-12))


def perm_p(x, y, n_perm=10000, seed=11):
    """Two-sided permutation p for Spearman rho (exact-ish, n=12)."""
    obs = spearman(x, y)
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    cnt = 0
    for _ in range(n_perm):
        if abs(spearman(x, rng.permutation(y))) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def load_keys():
    mat = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                      'materials.json').read_text(encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    assert len(keys) == 216
    c2es, e2c, c2g = {}, {}, {}
    for p in mat['pairs']:
        c2es.setdefault(p['c'], set()).add(p['e'])
        e2c[p['e']] = p['c']
        c2g[p['c']] = p['g']
    assert len(c2es) == 12
    for k in keys:
        head, e, tail = k.split('|')
        assert head[:2] in ('T1', 'T2', 'T3')
        if head.endswith('ISA'):
            assert tail == c2g[e2c[e]], k
        else:
            assert head.endswith('BASE') and tail == e2c[e], k
    return keys, c2es, e2c, c2g


def per_class_quantities(states, inj, keys, c2es, e2c, c2g):
    """Residual-domain ops -> alpha_resid, stab, alpha_raw per class."""
    h = np.asarray(states[inj], dtype=np.float64)        # (216, hidden)
    mu = h.mean(axis=0)
    resid_med = float(np.median(np.linalg.norm(h - mu, axis=1)))
    raw_med = float(np.median(np.linalg.norm(h, axis=1)))

    idx = {k: i for i, k in enumerate(keys)}
    ops = {}                                             # (c, t) -> vec
    ops_raw = {}
    for c in sorted(c2es):
        ents = c2es[c]
        for t in ('T1', 'T2', 'T3'):
            isa = [idx[f'{t}ISA|{e}|{c2g[c]}'] for e in sorted(ents)]
            base = [idx[f'{t}BASE|{e}|{c}'] for e in sorted(ents)]
            d = (h[isa].mean(axis=0) - h[base].mean(axis=0))
            ops[(c, t)] = d
            ops_raw[(c, t)] = d
    classes = sorted(c2es)
    alpha_resid, stab, alpha_raw = {}, {}, {}
    for c in classes:
        ns = [np.linalg.norm(ops[(c, t)]) for t in ('T1', 'T2', 'T3')]
        alpha_resid[c] = float(np.median(ns) / resid_med)
        alpha_raw[c] = float(np.median(ns) / raw_med)
        cs = [cos(ops[(c, a)], ops[(c, b)])
              for a, b in itertools.combinations(('T1', 'T2', 'T3'), 2)]
        stab[c] = float(np.median(cs))
    return {'alpha_resid': alpha_resid, 'stab': stab,
            'alpha_raw': alpha_raw, 'resid_med': resid_med,
            'raw_med': raw_med,
            'op_norms': {f'{c}|{t}': float(np.linalg.norm(ops[(c, t)]))
                         for c in classes for t in ('T1', 'T2', 'T3')}}


def run_analysis(states, inj, keys, c2es, e2c, c2g, inv1, n_perm=10000):
    q = per_class_quantities(states, inj, keys, c2es, e2c, c2g)
    classes = sorted(inv1)
    r1, p1 = perm_p([q['alpha_resid'][c] for c in classes],
                    [inv1[c] for c in classes], n_perm)
    r2, p2 = perm_p([q['stab'][c] for c in classes],
                    [inv1[c] for c in classes], n_perm)
    r3, p3 = perm_p([q['alpha_raw'][c] for c in classes],
                    [inv1[c] for c in classes], n_perm)
    g_z1 = bool(r1 >= 0.5 and p1 < 0.05)
    g_z2 = bool(r2 >= 0.5 and p2 < 0.05)
    g_z3 = bool(abs(r3) < abs(r1))
    out = {'quantities': q, 'inv1': inv1, 'classes': classes,
           'rho_alpha_resid': r1, 'p_alpha_resid': p1,
           'rho_stab': r2, 'p_stab': p2,
           'rho_alpha_raw': r3, 'p_alpha_raw': p3,
           'gates': {'G-Z1': g_z1, 'G-Z2': g_z2, 'G-Z3': g_z3}}
    n_pass = sum(out['gates'].values())
    out['verdict'] = ('RESDOM_CANDIDATE_PASS' if n_pass == 3 else
                      'RESDOM_CANDIDATE_PARTIAL' if n_pass >= 1 else
                      'RESDOM_CANDIDATE_REJECT')
    return out


def selftest():
    log('selftest begin')
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(41)
    hid, n_sent = 32, 216
    keys, c2es, e2c, c2g = load_keys()
    idx = {k: i for i, k in enumerate(keys)}
    classes = sorted(c2es)

    # ---- trap 1: planted structure recovers high rho -----------------
    op_dir = rng.normal(size=hid)
    op_dir /= np.linalg.norm(op_dir)
    X = rng.normal(0, 0.1, size=(n_sent, hid))
    closed = classes[:8]
    for c in classes:
        ents = sorted(c2es[c])
        for t in ('T1', 'T2', 'T3'):
            isa = [idx[f'{t}ISA|{e}|{c2g[c]}'] for e in ents]
            base = [idx[f'{t}BASE|{e}|{c}'] for e in ents]
            amp = 2.0 if c in closed else 0.0
            jitter = 0.0 if c in closed else rng.normal(0, 0.1, size=hid)
            for i in isa:
                X[i] += (amp * op_dir + jitter) / np.sqrt(len(isa))
            for i in base:
                X[i] -= (amp * op_dir + jitter) / np.sqrt(len(base))
    inv_fake = {c: (0.7 if c in closed else 0.1) for c in classes}
    r = run_analysis(X[None], 0, keys, c2es, e2c, c2g, inv_fake, n_perm=2000)
    assert r['rho_alpha_resid'] > 0.7, r['rho_alpha_resid']
    assert r['gates']['G-Z1'], 'trap1 magnitude gate'

    # ---- trap 2: pure noise -> |rho| small ---------------------------
    Xn = rng.normal(0, 1.0, size=(n_sent, hid))
    r2 = run_analysis(Xn[None], 0, keys, c2es, e2c, c2g, inv_fake, n_perm=2000)
    assert r2['p_alpha_resid'] > 0.05, (r2['rho_alpha_resid'],
                                        r2['p_alpha_resid'])

    # ---- trap 3: mu cancellation (adding constant shift is no-op) ----
    shift = rng.normal(0, 50.0, size=hid)
    r3 = run_analysis((X + shift[None, :])[None], 0, keys, c2es, e2c,
                      c2g, inv_fake, n_perm=2000)
    assert abs(r3['rho_alpha_resid'] - r['rho_alpha_resid']) < 1e-9
    assert abs(r3['quantities']['op_norms'][f'{classes[0]}|T1']
               - r['quantities']['op_norms'][f'{classes[0]}|T1']) < 1e-9

    # ---- trap 4: spearman sanity -------------------------------------
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) > 0.999
    assert abs(spearman([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [2, 1, 4, 3]) - 0.6) < 1e-9

    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main(smoke=False):
    log(f'main begin smoke={smoke}')
    inv = json.loads((ROOT / 'tests/glm5/result/p4030_chain/'
                      'report_main.json').read_text(encoding='utf-8'))
    inv1 = inv['cos_inv1_per_class']
    assert len(inv1) == 12
    keys, c2es, e2c, c2g = load_keys()
    results = {}
    for m in ('qwen14', 'gemma4'):
        st = np.load(f'tests/glm5/result/p4023_xmodel_frame/'
                     f'states_{m}.npy', mmap_mode='r')
        n_perm = 2000 if smoke else 10000
        results[m] = run_analysis(st, INJECT[m], keys, c2es, e2c, c2g,
                                  inv1, n_perm)
        r = results[m]
        log(f'{m}@L{INJECT[m]}: rho_alpha={r["rho_alpha_resid"]:.3f} '
            f'(p={r["p_alpha_resid"]:.4f}) rho_stab={r["rho_stab"]:.3f} '
            f'(p={r["p_stab"]:.4f}) rho_raw={r["rho_alpha_raw"]:.3f} '
            f'-> {r["verdict"]}')
    # robustness: sign agreement between models on main candidates
    rob = ('ROBUST' if
           (np.sign(results['qwen14']['rho_alpha_resid'])
            == np.sign(results['gemma4']['rho_alpha_resid'])
            and np.sign(results['qwen14']['rho_stab'])
            == np.sign(results['gemma4']['rho_stab']))
           else 'INCONSIST')
    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'smoke': smoke, 'inject': INJECT,
                 'n_classes': 12, 'n_perm': 2000 if smoke else 10000,
                 'materials_sha': hashlib.sha256(
                     (ROOT / 'tests/glm5/result/p4020_cone_src/'
                      'materials.json').read_bytes()).hexdigest()[:16]},
        'models': {m: {'rho_alpha_resid': r['rho_alpha_resid'],
                       'p_alpha_resid': r['p_alpha_resid'],
                       'rho_stab': r['rho_stab'], 'p_stab': r['p_stab'],
                       'rho_alpha_raw': r['rho_alpha_raw'],
                       'p_alpha_raw': r['p_alpha_raw'],
                       'gates': r['gates'], 'verdict': r['verdict'],
                       'quantities': r['quantities']}
                   for m, r in results.items()},
        'robustness': rob,
    }
    # verdict for the phase: qwen14 is the primary model
    report['verdict'] = results['qwen14']['verdict']
    out = RES / ('report_smoke.json' if smoke else 'report_main.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={report["verdict"]} robustness={rob}')
    log(f'report -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(smoke=(a.stage == 'smoke' or a.smoke))
