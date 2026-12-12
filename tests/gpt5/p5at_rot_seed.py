# -*- coding: utf-8 -*-
"""P5at (Phase 3917): rotation operator held-out seed robustness.

P5as (3912) protocol unchanged (even-train/odd-test held-out OOS R^2
with mismatched-row and constant baselines); fresh material seeds
re-captured and re-evaluated. Two seeds must agree.

seed A: P5as captures.npz (offline reuse, mismatch rng offsets 0/1)
seed B: fresh capture seed 39171 (arith) / 39172 (retr), offsets 2/3

Prereg: research/glm5/docs/P5AT_ROT_SEED_PREREG_v1.md
Verdicts: MACHINERY-FAIL / {SEED-ROBUST-DUAL,SEED-ROBUST-SINGLE,
SEED-FRAGILE}
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]
from kv_bf_glm9 import Engine  # noqa: E402
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402
import arith_p5h_glm9_twoobj as P5H  # noqa: E402
from p5as_rot_heldout import (  # noqa: E402
    capture_last, heldout_eval, fit_ridge, oos_r2)

OUT = Path('tests/gpt5/result/p5at_rot_seed')
OUT.mkdir(parents=True, exist_ok=True)
P5AS_Z = Path('tests/gpt5/result/p5as_rot_heldout/captures.npz')
SEED_B = (39171, 39172)   # arith, retrieval
N = 200
N_SMOKE = 24


def verdict_two(va, vb):
    """va/vb: verdict strings from p5as main body (rot|oper)."""
    if va == vb:
        if va == 'ROT-CONTENT-DUAL|DOMAIN-DISTINCT':
            return 'SEED-ROBUST-DUAL'
        if va.startswith('ROT-CONTENT'):
            return 'SEED-ROBUST-SINGLE'
        return 'SEED-ROBUST-NULL:' + va
    return 'SEED-FRAGILE:' + va + '#' + vb


def evaluate(Ha, Hr):
    A = heldout_eval('arith', Ha, 0)
    B = heldout_eval('retr', Hr, 1)
    rot = ('ROT-CONTENT-DUAL' if A['rot'] and B['rot'] else
           'ROT-CONTENT-SINGLE' if A['rot'] or B['rot'] else 'DRIFT-ONLY')
    if A['rot'] and B['rot']:
        Ua, Ub = A['Vt'][:8], B['Vt'][:8]
        sv = np.linalg.svd(Ua @ Ub.T, compute_uv=False)
        min_ang = float(np.degrees(np.arccos(min(1.0, float(sv.min())))))
    else:
        min_ang = None
    oper = ('DOMAIN-DISTINCT' if min_ang is not None and min_ang > 60 else
            'SHARED-OPERATOR' if min_ang is not None and min_ang < 30
            else 'OPER-ND' if min_ang is None else 'OPER-MIXED')
    return dict(verdict=rot + '|' + oper,
                arith={k: v for k, v in A.items()
                       if k not in ('W', 'Vt')},
                retr={k: v for k, v in B.items()
                      if k not in ('W', 'Vt')},
                min_angle=(None if min_ang is None else round(min_ang, 1)))


def main(smoke=False):
    n = N_SMOKE if smoke else N
    # seed A: P5as frozen captures (full n only)
    res = {}
    if not smoke:
        z = np.load(P5AS_Z)
        HaA = {36: z['a36'], 37: z['a37'], 38: z['a38']}
        HrA = {36: z['r36'], 37: z['r37'], 38: z['r38']}
        res['seedA'] = evaluate(HaA, HrA)
        print(f"seedA: {res['seedA']['verdict']}", flush=True)
    model = Engine()
    try:
        rows_a, _, _ = P5G.gen_add_fewshot(n, seed=SEED_B[0])
        print('arith B...', flush=True)
        HaB = capture_last(model, [r['prompt'] for r in rows_a])
        rows_r, _, _ = P5H.gen_twoobj(n, seed=SEED_B[1])
        print('retr B...', flush=True)
        HrB = capture_last(model, [r['prompt'] for r in rows_r])
    finally:
        model.close()
    res['seedB'] = evaluate(HaB, HrB)
    print(f"seedB: {res['seedB']['verdict']}", flush=True)
    if not smoke:
        v = verdict_two(res['seedA']['verdict'], res['seedB']['verdict'])
    else:
        v = 'SMOKE-ONLY:' + res['seedB']['verdict']
    body = dict(phase=3917, verdict=v, smoke=smoke,
                prereg='P5AT_ROT_SEED_PREREG_v1.md',
                seed_b_seeds=SEED_B, **res)
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'VERDICT: {v}', flush=True)
    return body


def selftest():
    rng = np.random.default_rng(0)
    W_true = rng.standard_normal((400, 400)) * 0.5
    Hs = []
    for sd in (1, 2):
        X = rng.standard_normal((300, 400))
        d = X @ W_true + 0.1 * rng.standard_normal((300, 400))
        Hs.append({36: X, 37: X, 38: X + d})
    ra, rb = evaluate(Hs[0], Hs[0]), evaluate(Hs[1], Hs[1])
    assert ra['verdict'] == rb['verdict'], (ra['verdict'], rb['verdict'])
    assert verdict_two(ra['verdict'], rb['verdict']).startswith(
        'SEED-ROBUST'), verdict_two(ra['verdict'], rb['verdict'])
    # noise displacements: both seeds null, consistent
    Hn = []
    for sd in (3, 4):
        X = rng.standard_normal((300, 400))
        Hn.append({36: X, 37: X, 38: X + 0.5 * rng.standard_normal((300, 400))})
    na, nb = evaluate(Hn[0], Hn[0]), evaluate(Hn[1], Hn[1])
    assert not na['arith']['rot'] and not nb['arith']['rot'], (na, nb)
    assert verdict_two(na['verdict'], nb['verdict']).startswith(
        'SEED-ROBUST-NULL'), verdict_two(na['verdict'], nb['verdict'])
    # fragile: one planted, one noise
    assert verdict_two(ra['verdict'], nb['verdict']).startswith(
        'SEED-FRAGILE')
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
