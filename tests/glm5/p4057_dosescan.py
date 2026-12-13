"""P4057 perp-ablation dose fine scan (glm4-9b, light GPU).
Reuses frozen p4053 pipeline functions (run_logits_ablate, load_axis,
cloze_margins) unchanged.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import hashlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
import p4053_causaxis as P53          # noqa: E402
from p3962_d2_qwen14_cross import build_batch  # noqa: E402,F401

SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC53 = ROOT / 'tests/glm5/result/p4053_causaxis'
RES = ROOT / 'tests/glm5/result/p4057_dosescan'
ALPHAS_PERP = (0.2, 0.4, 0.6, 0.8, 1.0)
ALPHAS_AXIS = (0.2, 0.8)
ALPHAS_RAND = (0.4, 0.8)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sign_test_pos(x):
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


def run_main():
    t0 = time.time()
    log('main begin (glm4-9b, reuse p4053 frozen pipeline)')
    # pipeline identity check against p4053 freeze record
    frozen_sha = (SRC53 / 'FREEZE_v1.sha256').read_text(
        encoding='utf-8').split()[1]
    src53 = (ROOT / 'tests/glm5/p4053_causaxis.py')
    live_sha = hashlib.sha256(src53.read_bytes()).hexdigest()[:16]
    assert live_sha == frozen_sha, \
        f'p4053 source drift: live={live_sha} frozen={frozen_sha}'
    log(f'p4053 pipeline sha verified {live_sha}')

    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    cloze_prompts = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    u, v = P53.load_axis()

    L0 = P53.run_logits_ablate(model, cloze_prompts, 'none', u, 0.0)
    mb = P53.cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 margin mean={np.mean(mb):.4f} '
        f'(4053 reference 3.3642)')
    assert abs(float(np.mean(mb)) - 3.3642) < 0.05, 'A0 drift'

    arms = {}
    for mode, alphas in (('perp', ALPHAS_PERP),
                         ('axis', ALPHAS_AXIS),
                         ('rand', ALPHAS_RAND)):
        d = u if mode == 'rand' and False else (u if mode in
                                                ('axis', 'perp') else v)
        for a in alphas:
            L = P53.run_logits_ablate(model, cloze_prompts, mode, d, a)
            ma = P53.cloze_margins(L, es, e2g, cand_ids)
            arms[f'{mode}@{a}'] = [ma[i] - mb[i]
                                   for i in range(len(es))]
            log(f'{mode}@{a}: mean dm={np.mean(arms[f"{mode}@{a}"]):.4f}'
                f' med={np.median(arms[f"{mode}@{a}"]):.4f}')

    # G-D1 crossover
    perp_curve = [float(np.mean(arms[f'perp@{a}']))
                  for a in ALPHAS_PERP]
    cross = None
    for i in range(len(perp_curve) - 1):
        if perp_curve[i] > 0 and perp_curve[i + 1] <= 0:
            cross = (ALPHAS_PERP[i], ALPHAS_PERP[i + 1])
            break
    g_d1 = cross is not None
    # G-D2 improvement peak significance
    best_i = int(np.argmax(perp_curve))
    best_a = ALPHAS_PERP[best_i]
    p_best = sign_test_pos(np.asarray(arms[f'perp@{best_a}']))
    g_d2 = bool(perp_curve[best_i] > 0.05 and p_best < 0.05)
    # G-D3 controls clean
    g_d3 = all(abs(float(np.mean(arms[f'rand@{a}']))) <= 0.03
               for a in ALPHAS_RAND)
    # G-D4 axis monotonic (damage increases with dose)
    dmg_axis_02 = -float(np.mean(arms['axis@0.2']))
    dmg_axis_08 = -float(np.mean(arms['axis@0.8']))
    g_d4 = bool(dmg_axis_08 > dmg_axis_02)
    if g_d1 and g_d2 and g_d3 and g_d4:
        verdict = 'INTERFERENCE_CURVE_CONFIRMED'
    elif g_d1 and not g_d2:
        verdict = 'CURVE_UNSIGNIFICANT'
    elif not g_d3:
        verdict = 'PIPELINE_FAIL'
    else:
        verdict = 'PARTIAL'
    res = {
        'meta': {'phase': 4057, 'pipeline': f'p4053 frozen {live_sha}',
                 'A0': float(np.mean(mb))},
        'arms_mean_dm': {k: round(float(np.mean(v)), 4)
                         for k, v in arms.items()},
        'arms_med_dm': {k: round(float(np.median(v)), 4)
                        for k, v in arms.items()},
        'perp_curve': [round(x, 4) for x in perp_curve],
        'crossover': cross, 'best_alpha': best_a,
        'best_p_sign': round(p_best, 5),
        'gates': {'G-D1': g_d1, 'G-D2': g_d2, 'G-D3': g_d3,
                  'G-D4': g_d4},
        'verdict': verdict,
        'elapsed_s': round(time.time() - t0, 1)}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    np.save(RES / 'dm_arms.npy',
            np.asarray([arms[f'{m}@{a}'] for m, al in
                        (('perp', ALPHAS_PERP), ('axis', ALPHAS_AXIS),
                         ('rand', ALPHAS_RAND))
                        for a in al]))
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    # trap1: crossover detection on synthetic dose-response
    curve1 = [0.2, 0.3, 0.1, -0.4, -1.0]
    cross = None
    for i in range(len(curve1) - 1):
        if curve1[i] > 0 and curve1[i + 1] <= 0:
            cross = (i, i + 1)
            break
    assert cross == (2, 3), f'trap1 {cross}'
    curve2 = [0.2, 0.4, 0.5, 0.6, 0.7]
    cross2 = None
    for i in range(len(curve2) - 1):
        if curve2[i] > 0 and curve2[i + 1] <= 0:
            cross2 = (i, i + 1)
    assert cross2 is None, 'trap1b'
    log('trap1 crossover detection PASS')
    # trap2: p4053 pipeline sha matches freeze record
    frozen_sha = (SRC53 / 'FREEZE_v1.sha256').read_text(
        encoding='utf-8').split()[1]
    live = hashlib.sha256((ROOT / 'tests/glm5/p4053_causaxis.py')
                          .read_bytes()).hexdigest()[:16]
    assert live == frozen_sha, f'trap2 sha {live} vs {frozen_sha}'
    log('trap2 pipeline identity PASS')
    # trap3: sign test sanity
    assert sign_test_pos([1.0] * 20 + [-1.0] * 5) < 0.01
    assert sign_test_pos([1.0] * 12 + [-1.0] * 12) > 0.9
    log('trap3 sign test PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)[:8]
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in P53.PARENTS]
    prompts = [f'{e}是一种{g}' for e in es for g in P53.PARENTS]
    u, v = P53.load_axis()
    L0 = P53.run_logits_ablate(model, prompts, 'none', u, 0.0)
    L1 = P53.run_logits_ablate(model, prompts, 'perp', u, 0.2)
    mb = P53.cloze_margins(L0, es, e2g, cand_ids)
    ma = P53.cloze_margins(L1, es, e2g, cand_ids)
    log(f'smoke A0={np.mean(mb):.3f} perp0.2={np.mean(ma):.3f}')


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
