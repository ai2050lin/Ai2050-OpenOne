"""P4058 gemma axis mu-parallel -> mu-perp transition anatomy (zero GPU).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
RES = ROOT / 'tests/glm5/result/p4058_transition'
BAND = list(range(24, 34))
SEED = 4058


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def class_ops(hr, idx, classes, ce, c2g, templates):
    rows = []
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for t in templates:
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{c}'])
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    return np.stack(rows)


def axis_from_ops(M):
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[0].astype(np.float64)


def load_20():
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    ents = sorted(e2c)
    return keys, idx, classes, ce, c2g, ents, e2c


def survey_gemma():
    st = np.load(SRC23 / 'states_gemma4.npy', mmap_mode='r')
    keys, idx, classes, ce, c2g, ents, e2c = load_20()
    out = {'axes': {}, 'mu_orth': {}, 'mu_orth_t': {}, 'cos_axis_totalop':
           {}, 'sigma1': {}, 'cross_seg': None}
    for L in BAND:
        h = np.asarray(st[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        M = class_ops(hr, idx, classes, ce, c2g, ('T1', 'T2', 'T3'))
        sv = np.linalg.svd(M, compute_uv=False)
        out['sigma1'][L] = round(float(sv[0] ** 2 / (sv ** 2).sum()), 4)
        u = axis_from_ops(M)
        out['axes'][L] = u
        out['mu_orth'][L] = round(abs(cos(u, mu)), 4)
        # total op mean direction (all entities x 3 templates)
        diffs = []
        for e in ents:
            for t in ('T1', 'T2', 'T3'):
                diffs.append(hr[idx[f'{t}ISA|{e}|{c2g[e]}']]
                             - hr[idx[f'{t}BASE|{e}|{e2c[e]}']])
        mop = np.mean(diffs, axis=0)
        out['cos_axis_totalop'][L] = round(abs(cos(u, mop)), 4)
        # per-template axes
        for t in ('T1', 'T2', 'T3'):
            Mt = class_ops(hr, idx, classes, ce, c2g, (t,))
            ut = axis_from_ops(Mt)
            out['mu_orth_t'].setdefault(t, {})[L] = \
                round(abs(cos(ut, mu)), 4)
    out['cross_seg'] = round(abs(cos(out['axes'][27],
                                     out['axes'][31])), 4)
    return out


def survey_glm_control():
    st = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    m = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    ents = sorted(e2c)
    out = {}
    for L in [33, 35, 38]:
        h = np.asarray(st[L], dtype=np.float64)
        hr = h - h.mean(axis=0)
        rows = []
        for c in classes:
            isa = [idx[f'Q0ISA|{e}'] for e in ce[c]]
            base = [idx[f'Q0BASE|{e}'] for e in ce[c]]
            rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
        u = axis_from_ops(np.stack(rows))
        diffs = [hr[idx[f'Q0ISA|{e}']] - hr[idx[f'Q0BASE|{e}']]
                 for e in ents]
        mop = np.mean(diffs, axis=0)
        out[L] = {'cos_axis_totalop': round(abs(cos(u, mop)), 4),
                  'mu_orth': round(abs(cos(u, h.mean(axis=0))), 4)}
    return out


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    g = survey_gemma()
    glm = survey_glm_control()
    # gates
    g_t1 = bool(g['cross_seg'] < 0.5)
    t_meds = {t: float(np.median([g['mu_orth_t'][t][L]
                                  for L in BAND if L <= 29]))
              for t in ('T1', 'T2', 'T3')}
    g_t2 = all(v > 0.7 for v in t_meds.values())
    cos26 = g['cos_axis_totalop'][26]
    g_t3 = bool(cos26 >= 0.8)
    tag1 = 'SWITCH' if g_t1 else 'ROTATED'
    tag2 = 'UNIFORM' if g_t2 else 'MIXED'
    tag3 = 'SHIFT' if g_t3 else 'OTHER'
    verdict = f'{tag1}-{tag2}-{tag3}'
    res = {'meta': {'phase': 4058, 'band': BAND},
           'gemma': {k: v for k, v in g.items() if k != 'axes'},
           'glm_control': glm,
           'template_mu_orth_med_L24_29': {t: round(v, 4)
                                           for t, v in t_meds.items()},
           'gates': {'G-T1': g_t1, 'G-T2': g_t2, 'G-T3': g_t3},
           'verdict': verdict,
           'elapsed_s': round(time.time() - t0, 1)}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'cross_seg |cos(ax27,ax31)|={g["cross_seg"]}')
    log(f'template mu_orth med L24-29: {t_meds}')
    log(f'cos(axis26,totalop)={cos26} | glm control: {glm}')
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    v = rng.standard_normal(H)
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    # trap1: identity switch detection
    c = abs(cos(u, v))
    assert c < 0.5, f'trap1 switch cos {c}'
    # trap1b: small rotation keeps cos high
    w = u + 0.3 * v
    w /= np.linalg.norm(w)
    assert abs(cos(u, w)) >= 0.5, 'trap1b rotated'
    log('trap1 switch/rotated PASS')
    # trap2: key counts per template
    keys, idx, classes, ce, c2g, ents, e2c = load_20()
    assert len(keys) == 216 and len(classes) == 12
    for c in classes:
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                assert f'{t}ISA|{e}|{c2g[e]}' in idx
                assert f'{t}BASE|{e}|{e2c[e]}' in idx
    log('trap2 key counts PASS')
    # trap3: mean_op single-entity manual
    st = np.load(SRC23 / 'states_gemma4.npy', mmap_mode='r')
    h = np.asarray(st[26], dtype=np.float64)
    hr = h - h.mean(axis=0)
    e0 = ents[0]
    manual = hr[idx[f'T1ISA|{e0}|{c2g[e0]}']] \
        - hr[idx[f'T1BASE|{e0}|{e2c[e0]}']]
    assert abs(np.linalg.norm(manual)) > 0
    d_all = [hr[idx[f'{t}ISA|{e}|{c2g[e]}']]
             - hr[idx[f'{t}BASE|{e}|{e2c[e]}']]
             for e in ents for t in ('T1', 'T2', 'T3')]
    assert len(d_all) == 108
    log('trap3 mean_op construction PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    g = survey_gemma()
    log(f"cross_seg={g['cross_seg']} mu_orth L24-29: "
        f"{[g['mu_orth'][L] for L in BAND[:6]]}")
    log(f"cos_axis_totalop L24-29: "
        f"{[g['cos_axis_totalop'][L] for L in BAND[:6]]}")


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
