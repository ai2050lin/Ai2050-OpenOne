"""P4064 gemma axis-switch mechanism: reorder vs new-write, template
attribution (zero GPU).

Stages: selftest | smoke | main
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
RES = ROOT / 'tests/glm5/result/p4064_switch'
SEED = 4064


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def axis_from_ops(M):
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a


def load_inputs():
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    ents = sorted(e2c)
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in ents if e2c[e] == c) for c in classes}
    st = np.load(SRC23 / 'states_gemma4.npy', mmap_mode='r')
    return st, idx, classes, ce, c2g


def run_analysis():
    st, idx, classes, ce, c2g = load_inputs()
    nL = st.shape[0]
    # proper class_ops (BASE key uses e2c[e], pass in via closure)
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m['pairs']}

    def cops(hr, templates):
        rows = []
        for c in classes:
            isa, base = [], []
            for e in ce[c]:
                for t in templates:
                    isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                    base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
            rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
        return np.stack(rows)

    axes, ops, v2s = {}, {}, {}
    for L in range(nL):
        h = np.asarray(st[L], dtype=np.float64)
        hr = h - h.mean(axis=0)
        M = cops(hr, ('T1', 'T2', 'T3'))
        ops[L] = M
        axes[L] = axis_from_ops(M)
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        v2 = Vt[1].astype(np.float64)
        if float(v2 @ M.mean(axis=0)) < 0:
            v2 = -v2
        v2s[L] = v2
    # A1: adjacent |cos| profile
    adj = {L: abs(cos(axes[L], axes[L + 1])) for L in range(nL - 1)}
    # A2: shadow test
    sh_fwd = abs(cos(axes[31], v2s[30]))   # u31 vs v2(op30)
    sh_bwd = abs(cos(axes[30], v2s[31]))   # u30 vs v2(op31)
    # A3: template attribution L29-32
    tmpl = {}
    for L in (29, 30, 31, 32):
        h = np.asarray(st[L], dtype=np.float64)
        hr = h - h.mean(axis=0)
        row = {}
        for t in ('T1', 'T2', 'T3'):
            Mt = cops(hr, (t,))
            row[t] = abs(cos(axis_from_ops(Mt), axes[L]))
        tmpl[L] = row
    return adj, sh_fwd, sh_bwd, tmpl, axes, v2s, nL


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    adj, sh_fwd, sh_bwd, tmpl, axes, v2s, nL = run_analysis()
    deep = {L: v for L, v in adj.items() if L >= 20}
    log('adjacent |cos| (L>=20):')
    for L in sorted(deep):
        log(f'  L{L}-L{L+1}: {deep[L]:.4f}')
    # G-W1: unique valley < 0.5, others >= 0.8
    valleys = [L for L, v in adj.items() if L >= 20 and v < 0.5]
    others = [v for L, v in adj.items() if L >= 20 and L not in valleys]
    g_w1 = bool(len(valleys) == 1 and min(others) >= 0.8) \
        if valleys else False
    log(f'valleys={valleys} sh_fwd={sh_fwd:.4f} sh_bwd={sh_bwd:.4f}')
    g_w2 = bool(max(sh_fwd, sh_bwd) >= 0.6)
    mech = 'SWITCH_REORDER' if g_w2 else 'SWITCH_NEW'
    # G-W3: template dominance
    dom = {}
    for L in (29, 30, 31, 32):
        best_t = max(tmpl[L], key=tmpl[L].get)
        best_v = tmpl[L][best_t]
        rest = [v for t, v in tmpl[L].items() if t != best_t]
        dom[L] = {'best': best_t, 'v': round(best_v, 4),
                  'gap': round(best_v - max(rest), 4)}
    g_w3 = any(d['gap'] >= 0.3 for d in dom.values())
    best_L = max(dom, key=lambda L: dom[L]['gap'])
    tname = dom[best_L]['best'] if g_w3 else 'NONE'
    verdict = f'{mech}-{tname}-BAND' if g_w1 else f'{mech}-{tname}-NOEVENT'
    res = {'meta': {'phase': 4064, 'n_layers': nL},
           'adjacent_cos': {str(L): round(v, 4)
                            for L, v in adj.items()},
           'shadow_fwd_u31_v2op30': round(sh_fwd, 4),
           'shadow_bwd_u30_v2op31': round(sh_bwd, 4),
           'template_attr': dom,
           'gates': {'G-W1_event': g_w1, 'G-W2_reorder': g_w2,
                     'G-W3_template': g_w3},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={time.time() - t0:.0f}s')


def run_smoke():
    log('smoke begin')
    adj, sh_fwd, sh_bwd, tmpl, *_ = run_analysis()
    log(f'smoke: L30-31 |cos|={adj[30]:.4f} shadows='
        f'{sh_fwd:.4f}/{sh_bwd:.4f}')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 32
    # trap1: synthetic reorder — op(L31) = op(L30) with swapped rows
    # (v1/v2 exchange) -> shadow test should catch u31 in v2(op30)
    u1 = rng.standard_normal(H)
    u1 /= np.linalg.norm(u1)
    u2 = rng.standard_normal(H)
    u2 -= u1 * (u2 @ u1)
    u2 /= np.linalg.norm(u2)
    M30 = np.stack([2.0 * u1 + 0.01 * rng.standard_normal(H)
                    for _ in range(8)])
    M31 = np.stack([2.0 * u2 + 0.01 * rng.standard_normal(H)
                    for _ in range(8)])
    a30 = axis_from_ops(M30)
    a31 = axis_from_ops(M31)
    _, _, Vt30 = np.linalg.svd(M30, full_matrices=False)
    v2_30 = Vt30[1].astype(np.float64)
    if float(v2_30 @ M30.mean(axis=0)) < 0:
        v2_30 = -v2_30
    sh = abs(cos(a31, v2_30))
    # synthetic case: u31 not in op30 row space -> shadow should be LOW
    assert sh < 0.6, f'trap1 synthetic new-write sh={sh}'
    # now true reorder case: M30 has both directions as rows
    M30b = np.vstack([M30, np.stack([2.0 * u2 + 0.01 *
                                     rng.standard_normal(H)
                                     for _ in range(4)])])
    _, _, Vt30b = np.linalg.svd(M30b, full_matrices=False)
    v2b = Vt30b[1].astype(np.float64)
    sh2 = abs(cos(a31, v2b))
    assert sh2 >= 0.6, f'trap1 reorder sh2={sh2}'
    log(f'trap1 shadow logic PASS (new-write {sh:.3f} < 0.6 <= '
        f'reorder {sh2:.3f})')

    # trap2: |cos| sign robustness
    assert abs(cos(a31, -a31)) <= 1.0000001
    assert abs(abs(cos(a31, -a31)) - 1) < 1e-9
    log('trap2 abs-cos sign robustness PASS')

    # trap3: 4058 cross-seg reproduction (cross-seg = |cos(ax27,ax31)|)
    _, _, _, _, axes, _, _ = run_analysis()
    ref = json.loads((ROOT / 'tests/glm5/result/p4058_transition/'
                      'report_main.json').read_text(
                          encoding='utf-8'))['gemma']['cross_seg']
    got = abs(cos(axes[27], axes[31]))
    assert abs(got - ref) <= 0.02, f'trap3 {got} vs 4058 {ref}'
    log(f'trap3 4058 cross-seg PASS ({got:.4f} vs {ref})')
    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
