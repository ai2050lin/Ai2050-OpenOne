# -*- coding: utf-8 -*-
"""P5al (Phase 3905): retrieval-domain L38 composite patch.

P5x (3884) showed in the arithmetic domain that re-applying the ones-
subspace increment at L38 drops the composite arm to the A38 level
(L38-CONFLICT) -> the L37-38 recomposition is a necessary computation
step (storage -> readout rotation). This phase ports the dual-window
protocol to the retrieval domain (two-object colour), where the carrier
window extends through L38 (P5q anchors: L36 flip 1.000, L38 flip 0.925).

Arms: A36 / A37 / A38 / ACOM(36+38) / ARAND, P5q patch construction
(V-projected source-minus-target delta, last-position replacement),
E1 displacement dynamics from the A36 arm.

Prereg: research/glm5/docs/P5AL_RETRIEVAL_L38_COMPOSITE_PREREG_v1.md
Verdicts: REPLICATION-DRIFT / MACHINERY-FAIL / TRANSITION-BYPASS /
L38-CONFLICT / PARTIAL-BYPASS.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F       # noqa: E402  (forward_src_last)
import arith_p5h_glm9_twoobj as P5H        # noqa: E402  (gen_twoobj, colour_floor)
import arith_p5x_glm9_dualwin as P5X       # noqa: E402  (capture_nat, run_arms)
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    colour_space, BATCH)
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/p5al_retrieval_l38_composite'
SEED = 38681
N = 200
SMOKE_N = 24
N_BLOCKS = 40
CAP_WINDOWS = (36, 37, 38, 39)
DYN_WINDOWS = (37, 38, 39)
FLOOR_GATE = 0.8
A36_GATE = 0.6
RAND_GATE = 0.10
BYPASS_MARGIN = 0.05
CONFLICT_MARGIN = 0.05


def verdict_from(floor_acc, f36, frand, fcom, f38):
    if floor_acc < FLOOR_GATE or f36 < A36_GATE:
        return 'REPLICATION-DRIFT'
    if frand > RAND_GATE:
        return 'MACHINERY-FAIL'
    if fcom >= f36 - BYPASS_MARGIN:
        return 'TRANSITION-BYPASS'
    if fcom <= f38 + CONFLICT_MARGIN:
        return 'L38-CONFLICT'
    return 'PARTIAL-BYPASS'


def report(vname, arms, dyn, sanity, smoke):
    msgs = {
        'TRANSITION-BYPASS':
            ('TRANSITION-BYPASS（E2）：检索域复合 patch 保持 A36 水平——'
             'L38 重施加子空间增量无冲突，检索域读出段可直接使用存储形式'
             '或相变点不在 L37-38：与算术域 L38-CONFLICT 实质分歧，'
             '旋转必要性按域分化。'),
        'L38-CONFLICT':
            ('L38-CONFLICT（E2）：检索域复合 patch 跌至 A38 水平——'
             'L37-38 重组必需跨域成立，存储→读出旋转普适。'),
        'PARTIAL-BYPASS':
            ('PARTIAL-BYPASS（E2）：复合 patch 介于两锚之间——部分冲突。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：floor<0.8 或 A36<0.6，P5q 锚未复现——'
             '判决不进账本。'),
        'MACHINERY-FAIL':
            ('MACHINERY-FAIL：rand 对照 flip>0.1——判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname],
                smoke=smoke, phase=3905,
                prereg='P5AL_RETRIEVAL_L38_COMPOSITE_PREREG_v1.md',
                arms=arms, dynamics=dyn, sanity=sanity)


def build_dirs(Hn, Hsrc, V_by_w, pairs, windows):
    D = {}
    for w in windows:
        V = V_by_w[w]
        D[w] = np.stack([V @ (V.T @ (Hsrc[w][pd['si']] - Hn[w][pd['i']]))
                         for pd in pairs])
    return D


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    rows_o, rows_s, pairs = P5H.gen_twoobj(n, seed=SEED)
    model = Engine()
    try:
        tok = model.tok
        p_orig = [r['prompt'] for r in rows_o]
        p_src = [r['prompt'] for r in rows_s]
        ci_idx = [COLORS.index(r['ci']) for r in rows_o]
        cids = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                         for c in COLORS])

        print('== Pass A: natural capture ==', flush=True)
        Hn, LG_nat = P5X.capture_nat(model, p_orig, CAP_WINDOWS)
        sanity = {}
        for w in CAP_WINDOWS:
            sd = float(np.std(Hn[w], axis=0).max())
            nm = float(np.linalg.norm(Hn[w], axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(sd, 4), norm=round(nm, 2))
            assert sd > 0 and nm > 5, (w, sd, nm)
        print(f'-- sanity {sanity}', flush=True)

        floor = P5H.colour_floor(model, rows_o, tok)
        f_acc = floor['acc'] if isinstance(floor, dict) else float(floor)
        print(f'floor: {floor}', flush=True)

        Hsrc = {w: P5F.forward_src_last(model, p_src, w) for w in CAP_WINDOWS}
        V_by_w = {w: colour_space(Hn[w], ci_idx, classes=sorted(set(ci_idx)))
                  for w in CAP_WINDOWS}
        D = build_dirs(Hn, Hsrc, V_by_w, pairs, CAP_WINDOWS)

        rng = np.random.default_rng(SEED)
        Dr = np.stack([rng.standard_normal(D[36].shape[1])
                       for _ in range(len(pairs))])
        Dr = Dr / np.maximum(np.linalg.norm(Dr, axis=1, keepdims=True),
                             1e-12) * np.maximum(
            np.linalg.norm(D[36], axis=1, keepdims=True), 1e-12)
        ZV = np.zeros((Hn[36].shape[1], 1))

        configs = {
            'A36': ([dict(w=36, H=Hn[36], D=D[36], V=ZV)], ()),
            'A37': ([dict(w=37, H=Hn[37], D=D[37], V=ZV)], ()),
            'A38': ([dict(w=38, H=Hn[38], D=D[38], V=ZV)], ()),
            'ACOM': ([dict(w=36, H=Hn[36], D=D[36], V=ZV),
                      dict(w=38, H=Hn[38], D=D[38], V=ZV)], ()),
            'ARAND': ([dict(w=36, H=Hn[36], D=Dr, V=ZV)], ()),
        }
        if not smoke:
            configs['A36'] = ([dict(w=36, H=Hn[36], D=D[36], V=ZV)],
                              DYN_WINDOWS)

        arms, dyn_caps = {}, {}
        for name, (sites, cap) in configs.items():
            LG, caps = P5X.run_arms(model, p_orig, pairs, sites, cap)
            fls = [int(int(np.argmax(LG[row, cids])) == cj)
                   for row, cj in enumerate(
                       [COLORS.index(pd['cj']) for pd in pairs])]
            arms[name] = dict(flip=round(float(np.mean(fls)), 6))
            if cap:
                dyn_caps[name] = caps
            print(f'-- {name}: flip {arms[name]["flip"]:.4f}', flush=True)

        dyn = {}
        if 'A36' in dyn_caps:
            caps = dyn_caps['A36']
            V36 = V_by_w[36]
            for b in DYN_WINDOWS:
                # displacement vs natural trajectory at the same block
                d = caps[b] - Hn[b]
                nn = float(np.linalg.norm(d, axis=1).mean())
                share = float(np.mean(
                    np.linalg.norm(d @ V36, axis=1)
                    / np.maximum(np.linalg.norm(d, axis=1), 1e-12)))
                dyn[str(b)] = dict(disp_norm=round(nn, 2),
                                   share36=round(share, 4))
            print(f'-- dynamics {dyn}', flush=True)

        vname = verdict_from(f_acc, arms['A36']['flip'],
                             arms['ARAND']['flip'], arms['ACOM']['flip'],
                             arms['A38']['flip'])
        body = report(vname, arms, dyn, dict(floor=floor, capture=sanity),
                      smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: f36=%.3f f37=%.3f f38=%.3f fcom=%.3f frand=%.3f' % (
            arms['A36']['flip'], arms['A37']['flip'], arms['A38']['flip'],
            arms['ACOM']['flip'], arms['ARAND']['flip']), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    assert verdict_from(1.0, 1.0, 0.0, 0.98, 0.925) == 'TRANSITION-BYPASS'
    assert verdict_from(1.0, 1.0, 0.0, 0.90, 0.925) == 'L38-CONFLICT'
    assert verdict_from(1.0, 1.0, 0.0, 0.93, 0.925) == 'L38-CONFLICT'
    # PARTIAL band only exists when the A36/A38 gap exceeds 0.10
    assert verdict_from(1.0, 1.0, 0.0, 0.70, 0.40) == 'PARTIAL-BYPASS'
    assert verdict_from(1.0, 0.5, 0.0, 0.90, 0.925) == 'REPLICATION-DRIFT'
    assert verdict_from(0.7, 1.0, 0.0, 0.90, 0.925) == 'REPLICATION-DRIFT'
    assert verdict_from(1.0, 1.0, 0.2, 0.90, 0.925) == 'MACHINERY-FAIL'
    # gate order: bypass wins over conflict in the overlap band
    assert verdict_from(1.0, 1.0, 0.0, 0.96, 0.95) == 'TRANSITION-BYPASS'
    # flip semantics
    sub = np.array([0.1, 0.3, 2.0])
    assert int(int(np.argmax(sub)) == 2) == 1
    assert isinstance(report('L38-CONFLICT', {}, {}, {}, True), dict)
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
