"""P4067 qwen14 injection replication + nonlinear dose segment
(Qwen3-14B, light GPU). Reuses frozen P4053 pipeline functions
(run_logits_ablate, cloze_margins) unchanged; qwen axis from the
P4059 frozen recipe (p4023 states L35, class-level T1-3 ops).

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
import p4053_causaxis as P53          # noqa: E402

SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
RES = ROOT / 'tests/glm5/result/p4067_qweninject'
AX_L = 35
ALPHAS_PERP = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
ALPHAS_AXIS = (0.2, 0.8)
ALPHAS_RAND = (0.4, 0.8)
SEED = 4067


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sign_test_pos(x):
    return P53.sign_test_pos(x) if hasattr(P53, 'sign_test_pos') \
        else sign_test_pos_impl(x)


def sign_test_pos_impl(x):
    x = np.asarray(x, dtype=float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0
    npos = int((x > 0).sum())
    from math import comb
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n) * 2
    return min(1.0, p)


def load_axis_qwen(L=AX_L):
    """P4059 frozen recipe inline replica (states_qwen14 L35,
    class-level T1-3 ISA-BASE op SVD Vt[0]; sign unnormalized --
    injection math is sign-invariant)."""
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(SRC23 / 'states_qwen14.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    h = np.asarray(st[L], dtype=np.float64)
    hr = h - h.mean(axis=0)
    rows = []
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    M = np.stack(rows)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    u = Vt[0].astype(np.float64)
    return u, M, classes


def run_arms(model, es, e2g, cand_ids):
    cloze_prompts = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    u, v = axes_for_inject()
    L0 = P53.run_logits_ablate(model, cloze_prompts, 'none', u, 0.0)
    mb = P53.cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 margin mean={np.mean(mb):.4f} min={np.min(mb):.4f}')
    arms = {}
    for mode, alphas in (('perp', ALPHAS_PERP),
                         ('axis', ALPHAS_AXIS),
                         ('rand', ALPHAS_RAND)):
        d = u if mode != 'rand' else v
        for a in alphas:
            L = P53.run_logits_ablate(model, cloze_prompts, mode, d, a)
            ma = P53.cloze_margins(L, es, e2g, cand_ids)
            dm = [ma[i] - mb[i] for i in range(len(es))]
            arms[f'{mode}@{a}'] = dm
            log(f'{mode}@{a}: mean dm={np.mean(dm):.4f} '
                f'med={np.median(dm):.4f} '
                f'p={sign_test_pos_impl(dm):.4f}')
    return arms, mb, u, v


def axes_for_inject():
    u, M, classes = load_axis_qwen()
    rng = np.random.default_rng(SEED)
    v = rng.standard_normal(u.shape[0])
    v /= np.linalg.norm(v)
    return u, v


def posrate_ok(mb):
    mb = np.asarray(mb)
    return bool(np.isfinite(mb).all() and mb.mean() > 0
                and float(np.mean(mb > 0)) >= 0.8)


def run_main():
    t0 = time.time()
    log('main begin (qwen14, reuse P4053 frozen pipeline)')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)
    from kv_bf_qwen14 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    assert len(set(cand_ids)) == len(P53.PARENTS)
    arms, mb, u, v = run_arms(model, es, e2g, cand_ids)
    model.close()
    # v3: recompute op matrix for align metric (was NameError in v2)
    _, M, _ = load_axis_qwen()
    # trap3 baseline sanity (v2: margins are TRUE-parent vs other-6;
    # hard entities may be negative at baseline — require mean>0 and
    # positive rate >= 0.8)
    posrate = float(np.mean(np.asarray(mb) > 0))
    assert np.isfinite(mb).all() and np.mean(mb) > 0 and posrate >= 0.8, \
        f'trap3 A0 margins invalid: mean={np.mean(mb)} posrate={posrate}'
    log(f"trap3 PASS (A0 mean={np.mean(mb):.4f} posrate={posrate:.2f})")
    # gates
    mean_dm = {k: float(np.mean(v_)) for k, v_ in arms.items()}
    p_perp04 = sign_test_pos_impl(arms['perp@0.4'])
    g_q1 = bool(mean_dm['perp@0.4'] > 0 and p_perp04 < 0.05
                and mean_dm['perp@1.0'] < 0)
    g_q2 = bool(mean_dm['perp@0.4'] > mean_dm['perp@0.2']
                and mean_dm['perp@1.0'] < mean_dm['perp@0.8']
                < mean_dm['perp@0.4'])
    astar = None
    for a in ALPHAS_PERP:
        if mean_dm[f'perp@{a}'] < 0:
            astar = a
            break
    g_q3 = bool(abs(mean_dm['axis@0.8']) > abs(mean_dm['rand@0.8']))
    verdict = (f"QWEN_REPL_{'PASS' if g_q1 else 'FAIL'}_"
               f"NONLIN_{'CONFIRM' if g_q2 else 'ABSENT'}_"
               f"SPEC_{'PASS' if g_q3 else 'FAIL'}")
    res = dict(meta=dict(phase=4067, model='Qwen3-14B', abl_l=P53.ABL_L,
                         n_prompts=len(es) * len(P53.PARENTS),
                         ax_l=AX_L),
               a0_margin_mean=float(np.mean(mb)),
               a0_margin_min=float(np.min(mb)),
               mean_dm=mean_dm,
               med_dm={k: float(np.median(v_))
                       for k, v_ in arms.items()},
               p_sign={k: sign_test_pos_impl(v_)
                       for k, v_ in arms.items()},
               alpha_star=astar,
               axis_op_align_med=float(np.median(
                   [abs(float(u @ M[i])) /
                    (np.linalg.norm(M[i]) + 1e-12)
                    for i in range(M.shape[0])])),
               gates={'G-Q1_repl': g_q1, 'G-Q2_nonlin': g_q2,
                      'G-Q3_spec': g_q3},
               verdict=verdict)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f"verdict={verdict} gates={res['gates']} alpha*={astar} "
        f"elapsed={time.time() - t0:.0f}s")


def run_smoke():
    log('smoke begin (qwen14, subset entities=6)')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2g)[:6]
    from kv_bf_qwen14 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    u, v = axes_for_inject()
    cloze = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    L0 = P53.run_logits_ablate(model, cloze, 'none', u, 0.0)
    mb = P53.cloze_margins(L0, es, e2g, cand_ids)
    log(f'smoke A0 margin mean={np.mean(mb):.4f} min={np.min(mb):.4f}')
    L1 = P53.run_logits_ablate(model, cloze, 'perp', u, 0.4)
    ma = P53.cloze_margins(L1, es, e2g, cand_ids)
    dm_smoke = [ma[i] - mb[i] for i in range(len(es))]
    log(f'smoke perp@0.4 mean dm={np.mean(dm_smoke):.4f}')
    model.close()
    # smoke subset (6 entities) too small for posrate criterion;
    # structural check only — full criterion enforced in main
    mb = np.asarray(mb)
    assert np.isfinite(mb).all() and mb.mean() > 0, \
        f'smoke A0 margins invalid: mean={mb.mean()}'
    log('smoke OK')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    h_par = rng.standard_normal((8, H)) * (u[None, :] * 3.0 + 0.1)
    # trap1: injection math
    def axis_ab(h, a, d):
        uc = h @ d
        return h - a * uc[:, None] * d[None, :]

    def perp_ab(h, a, d):
        uc = h @ d
        return h - a * (h - uc[:, None] * d[None, :])
    h1 = axis_ab(h_par, 1.0, u)
    assert np.abs(h1 @ u).max() < 1e-9, 'trap1 axis@1 not zeroed'
    h2 = perp_ab(h_par, 0.4, u)
    assert np.abs((h2 - h_par) @ u).max() < 1e-9, 'trap1 perp axis shift'
    assert np.allclose(np.linalg.norm(h2 - (h2 @ u)[:, None] * u, axis=1),
                       0.6 * np.linalg.norm(h_par -
                                            (h_par @ u)[:, None] * u,
                                            axis=1)), 'trap1 perp scale'
    mu = rng.standard_normal(H)
    mu /= np.linalg.norm(mu)
    assert np.abs(axis_ab(h_par, 0.8, u) - axis_ab(h_par, 0.8,
                                                   -u)).max() < 1e-9
    assert np.abs(perp_ab(h_par, 0.8, u) - perp_ab(h_par, 0.8,
                                                   -u)).max() < 1e-9
    log('trap1 injection math PASS (axis zero / perp preserve+scale / '
        'sign-invariant)')
    # trap2: qwen axis anchor
    u2, M, classes = load_axis_qwen()
    assert abs(np.linalg.norm(u2) - 1) < 1e-9
    align = [abs(float(u2 @ M[i])) / (np.linalg.norm(M[i]) + 1e-12)
             for i in range(M.shape[0])]
    med = float(np.median(align))
    log(f'trap2 qwen axis anchor PASS (norm=1, op align med={med:.3f})')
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
