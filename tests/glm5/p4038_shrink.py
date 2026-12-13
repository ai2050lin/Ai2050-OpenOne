# -*- coding: utf-8 -*-
"""P4038: gemma effect-size shrinkage localization (zero-GPU, frozen artifacts).

Sources:
  - p4034 reports (sweep curves, alpha_nat, op/h)
  - p4023 states (4020 materials, 216 sentences, width-2, all layers)
Gates G-N1 / G-N2 / G-N3 frozen in PREREG_v1.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R34 = ROOT / 'tests/glm5/result/p4034_xsteer'
R23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
OUT = ROOT / 'tests/glm5/result/p4038_shrink'

INJECT = {'qwen': 34, 'gemma': 29}
N_LAYERS = {'qwen': 40, 'gemma': 34}
DOSES = [0.25, 0.5, 1.0, 1.5, 2.0]


def log(msg):
    print(msg, flush=True)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def slope_through_origin(eps, dy):
    """LS slope with intercept fixed at 0; also max relative nonlinearity."""
    eps = np.asarray(eps, float)
    dy = np.asarray(dy, float)
    k = float((eps @ dy) / (eps @ eps))
    pred = k * eps
    resid = np.abs(dy - pred)
    nonlin = float(np.max(resid / np.maximum(np.abs(pred), 1e-12)))
    return k, nonlin


def decompose(states, inj, c2es, keys):
    """Shared-mean decomposition + per-(subclass,template) class operator.

    states: (n_layers, n_sent, hidden); sentence i corresponds to keys[i].
    keys entries: 'T1ISA|e|g' (ISA tail = 大类 g) or 'T1BASE|e|c' (BASE tail
    = 子类 c), per 4020 materials convention.
    Returns dict with med norms and per-(c,t) op norms.
    """
    h = np.asarray(states[inj], dtype=np.float64)          # (216, hidden)
    mu = h.mean(axis=0)
    norms = np.linalg.norm(h, axis=1)
    resid = h - mu
    rnorms = np.linalg.norm(resid, axis=1)
    shared_share = float(np.linalg.norm(mu) / np.median(norms))

    ops = {}
    for c in sorted(c2es):
        ents = c2es[c]
        for t in ('T1', 'T2', 'T3'):
            isa = [i for i, k in enumerate(keys)
                   if k.startswith(t + 'ISA|') and k.split('|')[1] in ents]
            base = [i for i, k in enumerate(keys)
                    if k.startswith(t + 'BASE|') and k.endswith('|' + c)]
            assert len(isa) == 3 and len(base) == 3, (c, t, len(isa), len(base))
            ops[(c, t)] = h[isa].mean(axis=0) - h[base].mean(axis=0)
    opn = {k: float(np.linalg.norm(v)) for k, v in ops.items()}
    op_med_h = float(np.median(list(opn.values())))
    # residual-domain operator: project ISA-BASE contrast after removing mu
    ops_r = {k: v - (v @ mu) / max(mu @ mu, 1e-12) * mu for k, v in ops.items()}
    op_med_r = float(np.median([np.linalg.norm(v) for v in ops_r.values()]))
    return {'shared_share': shared_share,
            'h_med': float(np.median(norms)),
            'resid_med': float(np.median(rnorms)),
            'op_med_h': op_med_h, 'op_med_resid': op_med_r,
            'op_h': op_med_h / float(np.median(norms)),
            'op_resid': op_med_r / float(np.median(rnorms))}


def run_main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {m: json.loads((R34 / f'report_main_{m}.json').read_text(
        encoding='utf-8')) for m in ('qwen', 'gemma')}

    # ---- 1. epsilon-normalized dose-response (G-N1, G-N3) -------------
    slopes = {}
    for m in ('qwen', 'gemma'):
        r = rep[m]
        a = r['alpha_nat']
        sw = r['sweep_delta_cos']
        same = [float(np.median(sw[str(d)]['same'])) for d in DOSES]
        rand = [float(np.median(sw[str(d)]['rand'])) for d in DOSES]
        eps = [a * d for d in DOSES]
        k_s, nl_s = slope_through_origin(eps, same)
        k_r, nl_r = slope_through_origin(eps, rand)
        slopes[m] = {'alpha_nat': a, 'eps': eps, 'same': same, 'rand': rand,
                     'slope_same': k_s, 'nonlin_same': nl_s,
                     'slope_rand': k_r, 'nonlin_rand': nl_r,
                     'spec_ratio': k_s / max(abs(k_r), 1e-12)}
        log(f'{m}: slope_same/eps={k_s:.4f} nonlin={nl_s:.3f} '
            f'slope_rand/eps={k_r:.5f} spec={slopes[m]["spec_ratio"]:.1f}')
    ratio = slopes['gemma']['slope_same'] / slopes['qwen']['slope_same']
    g_n1 = bool(0.5 <= ratio <= 2.0
                and max(slopes['qwen']['nonlin_same'],
                        slopes['gemma']['nonlin_same']) < 0.5)
    log(f'slope ratio G/Q = {ratio:.3f}  G-N1 = {g_n1}')

    # ---- 2. norm decomposition at inject layers (G-N2) ----------------
    dec = {}
    for m in ('qwen', 'gemma'):
        mat = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                          'materials.json').read_text(encoding='utf-8'))
        keys = sorted(mat['sentences'].keys())
        st = np.load(R23 / f'states_{"qwen14" if m == "qwen" else "gemma4"}.npy',
                     mmap_mode='r')
        assert st.shape[0] == N_LAYERS[m] and st.shape[1] == len(keys)
        c2es = {}
        for p in mat['pairs']:
            c2es.setdefault(p['c'], set()).add(p['e'])
        dec[m] = decompose(st, INJECT[m], c2es, keys)
        log(f'{m} decomp @L{INJECT[m]}: shared={dec[m]["shared_share"]:.4f} '
            f'h_med={dec[m]["h_med"]:.1f} op/h={dec[m]["op_h"]:.4f} '
            f'op/resid={dec[m]["op_resid"]:.4f}')
    s_ratio = dec['gemma']['shared_share'] / max(dec['qwen']['shared_share'], 1e-12)
    or_ratio = (dec['gemma']['op_resid'] / max(dec['qwen']['op_resid'], 1e-12))
    g_n2 = bool(s_ratio >= 2.0 and or_ratio >= 0.5)
    log(f'shared ratio G/Q={s_ratio:.2f}  op_resid ratio G/Q={or_ratio:.3f}  '
        f'G-N2 = {g_n2}')

    # h_norm cross-source sanity (4034 single-BASE vs 4023 median)
    hn = {m: rep[m]['h_norm'] / dec[m]['h_med'] for m in ('qwen', 'gemma')}
    xsource_ok = all(0.5 < v < 2.0 for v in hn.values())
    log(f'h_norm cross-source ratios: qwen={hn["qwen"]:.3f} '
        f'gemma={hn["gemma"]:.3f} ok={xsource_ok}')

    # ---- 3. specificity (G-N3) ----------------------------------------
    g_n3 = all(slopes[m]['spec_ratio'] >= 5.0 for m in ('qwen', 'gemma'))
    log(f'spec ratios: qwen={slopes["qwen"]["spec_ratio"]:.1f} '
        f'gemma={slopes["gemma"]["spec_ratio"]:.1f}  G-N3 = {g_n3}')

    # ---- verdict -------------------------------------------------------
    if g_n1 and g_n2 and g_n3:
        verdict = 'SHRINK_NORM_ARTIFACT'
    elif g_n1:
        verdict = 'SHRINK_PARTIAL_ARTIFACT'
    else:
        verdict = 'SHRINK_REAL_DEGRADATION'
    log('verdict: ' + verdict)

    t3 = {m: rep[m]['g_T3'] for m in ('qwen', 'gemma')}
    report = {
        'verdict': verdict,
        'gates': {'G_N1': g_n1, 'G_N2': g_n2, 'G_N3': g_n3},
        'slope_ratio_GQ': ratio,
        'slopes': slopes,
        'decomp': dec,
        'shared_ratio_GQ': s_ratio,
        'op_resid_ratio_GQ': or_ratio,
        'hnorm_cross_source': {'ratio': hn, 'ok': xsource_ok},
        't3_transfer': t3,
        'meta': {'mode': 'main', 'zero_gpu': True,
                 'inject': INJECT,
                 'sources': {str(p): sha256(p)[:16]
                             for p in [R34 / 'report_main_qwen.json',
                                       R34 / 'report_main_gemma.json',
                                       R23 / 'states_qwen14.npy',
                                       R23 / 'states_gemma4.npy',
                                       ROOT / 'tests/glm5/result/p4020_cone_src/'
                                       'materials.json']}},
    }
    (OUT / 'report_main.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    log('report written')


def run_selftest():
    res = {}
    rng = np.random.default_rng(11)

    # 1) slope_through_origin on exact linear data
    eps = np.array([0.1, 0.2, 0.4, 0.8])
    k, nl = slope_through_origin(eps, 3.0 * eps)
    assert abs(k - 3.0) < 1e-9 and nl < 1e-9, (k, nl)
    # nonlinear case detected
    k2, nl2 = slope_through_origin(eps, 3.0 * eps + 5.0)
    assert nl2 > 0.5, (k2, nl2)
    res['s1'] = 'ok'

    # 2) decomposition on synthetic states with planted shared + op
    n_sent, hid = 36, 16
    keys = []
    c2es = {'S1': {'e0', 'e1', 'e2'}, 'S2': {'e3', 'e4', 'e5'}}
    ents2 = set()
    for t in ('T1', 'T2', 'T3'):
        for e in range(3):
            ents2.add(f'e{e}')
    for t in ('T1', 'T2', 'T3'):
        for e in range(3):
            keys.append(f'{t}ISA|e{e}|G1')
            keys.append(f'{t}BASE|e{e}|S1')
            keys.append(f'{t}ISA|e{e + 3}|G2')
            keys.append(f'{t}BASE|e{e + 3}|S2')
    assert len(keys) == n_sent
    mu_dir = rng.normal(size=hid)
    mu_dir /= np.linalg.norm(mu_dir)
    X = rng.normal(scale=0.1, size=(n_sent, hid)) + 50 * mu_dir[None, :]
    # plant op: add +1*mu-free direction to ISA rows of S1
    op_dir = rng.normal(size=hid)
    op_dir -= (op_dir @ mu_dir) * mu_dir
    op_dir /= np.linalg.norm(op_dir)
    for i, k in enumerate(keys):
        if k.split('|')[0].endswith('ISA'):
            X[i] += 2.0 * op_dir
    states = np.zeros((3, n_sent, hid))
    states[1] = X
    d = decompose(states, 1, c2es, keys)
    # planted op norm 2.0 vs h ~50 -> op/h ~0.04, op/resid ~ 2/(~0.1*sqrt(16)) large
    assert d['shared_share'] > 0.9, d['shared_share']
    assert abs(d['op_med_h'] - 2.0) < 0.15, d['op_med_h']
    assert d['op_resid'] > 10 * d['op_h'], (d['op_resid'], d['op_h'])
    res['s2'] = 'ok'

    # 3) S2 without planted op must have near-zero op on planted axis
    X2 = X.copy()
    for i, k in enumerate(keys):
        if k.split('|')[0].endswith('ISA'):
            X2[i] -= 2.0 * op_dir
    states[1] = X2
    d2 = decompose(states, 1, c2es, keys)
    # noise-only op: E|mean-diff| norm ~ 0.1*sqrt(16)*sqrt(2/3) ~ 0.33
    assert abs(d2['op_med_h'] - 0.0) < 0.6, d2['op_med_h']
    assert d2['op_med_h'] < 0.5 * d['op_med_h']
    res['s3'] = 'ok'

    (OUT / 'selftest_sha.json').write_text(
        json.dumps({'results': res, 'sha_script': sha256(__file__)[:16]},
                   ensure_ascii=False), encoding='utf-8')
    log('selftest PASS: ' + json.dumps(res))


def run_smoke():
    # smoke = main on a reduced slice: only dose subset 0.5/1.0/2.0 and
    # states decomposition restricted to T1 templates (verdict not logged
    # as official; pipeline health only)
    rep = {m: json.loads((R34 / f'report_main_{m}.json').read_text(
        encoding='utf-8')) for m in ('qwen', 'gemma')}
    for m in ('qwen', 'gemma'):
        sw = rep[m]['sweep_delta_cos']
        a = rep[m]['alpha_nat']
        for d in ('0.5', '1.0', '2.0'):
            v = float(np.median(sw[d]['same']))
            log(f'smoke {m} dose={d} eps={a * float(d):.4f} same_med={v:.4f}')
        mat = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                          'materials.json').read_text(encoding='utf-8'))
        keys = sorted(mat['sentences'].keys())
        st = np.load(R23 / f'states_{"qwen14" if m == "qwen" else "gemma4"}.npy',
                     mmap_mode='r')
        h = np.asarray(st[INJECT[m]][::3], dtype=np.float64)  # thin slice
        mu = h.mean(axis=0)
        log(f'smoke {m} slice shared={np.linalg.norm(mu) / np.median(np.linalg.norm(h, axis=1)):.3f}')
    (OUT / 'report_smoke.json').write_text(
        json.dumps({'pipeline': 'ok'}, ensure_ascii=False), encoding='utf-8')
    log('smoke PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[a.stage]()
