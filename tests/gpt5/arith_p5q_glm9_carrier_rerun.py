# -*- coding: utf-8 -*-
"""P5q (Phase 3877): E2 capture-machinery bug audit and corrected carrier
rerun -- P5h/P5m protocol with FIXED layer-state capture.

Bug (audit): forward_blocks(model, xb, ang, mask, b, b) is a NO-OP
(range(b, b) empty). P5f/g/h/j capture loops silently captured token
EMBEDDINGS instead of layer-w states; the last token is shared across the
template family, so captured rows were identical across prompts (std=0).
All E2 scans in P5f/g/h/j/k/m are invalid-by-bug; this phase re-runs the
P5h/P5m three-arm carrier question with the corrected capture
(state AFTER block w: forward_blocks(b, b+1) per block, P3m convention).

Prereg: COLOUR_P5Q_GLM9_CARRIER_RERUN_PREREG_v1.md (gates frozen).
Verdicts: COMPETITION-KEY / COMPETITION-PARTIAL / BINDING-KEY /
ANOMALY-B-ONLY / CARRY-ABSENT-GENERAL / CARRIER-DRIFT / MATERIAL-WEAK /
MACHINERY-FAIL.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F  # noqa: E402  (forward_src_last)
import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (gen_twoobj, colour_floor)
import arith_p5m_glm9_interfere as P5M  # noqa: E402  (rows_b, rows_c, verdict)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5q_glm9_carrier_rerun'
SEED = 38681
N = 200
WINDOWS = (16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
FLOOR_GATE = 0.8
N_BLOCKS = 40
ONSET_FLIP = 0.5
WEAK_MIN = 0.1


def full_scan_v2(model, rows_o, rows_s, pairs, model_tok, windows):
    """Corrected P5H.full_scan: capture state AFTER block w
    (forward_blocks per block with (b, b+1)), then colour_space + probe-LES."""
    p_orig = [r['prompt'] for r in rows_o]
    p_src = [r['prompt'] for r in rows_s]
    ci_idx = [COLORS.index(r['ci']) for r in rows_o]

    Hw = {w: [] for w in windows}
    LG_base = []
    with model.t.no_grad():
        for st in range(0, len(p_orig), BATCH):
            xb, ang, mask = prepare(model, p_orig[st:st + BATCH])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in windows:
                    Hw[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG_base.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'scan packet {st // BATCH + 1}/'
                  f'{(len(p_orig) + BATCH - 1) // BATCH}', flush=True)
    Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
    LG_base_c = np.concatenate(LG_base, 0)
    cids = np.array([model_tok.encode(' ' + c, add_special_tokens=False)[0]
                     for c in COLORS])

    # machine sanity gate (3877): rows must differ, norms must be real
    for w in windows:
        sd = float(np.std(Hw[w], axis=0).max())
        nm = float(np.linalg.norm(Hw[w], axis=1).mean())
        assert sd > 0, f'rows identical at L{w} -> embedding capture bug'
        assert nm > 5.0, f'||Hw|| {nm} too small at L{w}'
        print(f'-- sanity L{w}: ||H|| {nm:.2f} row-std {sd:.4f}', flush=True)

    flip_prof, med_prof = {}, {}
    for w in windows:
        Hout_src = P5F.forward_src_last(model, p_src, w)
        V = colour_space(Hw[w], ci_idx, classes=sorted(set(ci_idx)))
        D = [V @ (V.T @ (Hout_src[pd['si']] - Hw[w][pd['i']])) for pd in pairs]
        LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
        dfs, fls = [], []
        for row, pd in enumerate(pairs):
            lg = LG[row, cids]
            dfs.append(delta_flip(lg, LG_base_c[pd['i']],
                                  COLORS.index(pd['ci']), COLORS.index(pd['cj'])))
            fls.append(flip_rate(lg, COLORS.index(pd['ci']),
                                 COLORS.index(pd['cj'])))
        flip_prof[w] = round(float(np.mean(fls)), 6)
        med_prof[w] = round(float(np.median(dfs)), 6)
        print(f'-- L{w}: med {med_prof[w]:.4f} flip {flip_prof[w]:.3f}',
              flush=True)
    return flip_prof, med_prof


def scan_arm(model, rows_o, rows_s, pairs, model_tok, windows, name):
    print(f'== arm {name}: floor ==', flush=True)
    f = P5H.colour_floor(model, rows_o, model_tok)
    print(f'floor[{name}]: {f}', flush=True)
    print(f'== arm {name}: corrected full_scan ==', flush=True)
    flip_prof, med_prof = full_scan_v2(model, rows_o, rows_s, pairs,
                                       model_tok, windows)
    return dict(floor=f,
                flip={str(k): v for k, v in flip_prof.items()},
                med={str(k): v for k, v in med_prof.items()},
                max_flip=max(flip_prof.values()))


def verdict_q(fa, fb, fc, maxa, maxb, maxc):
    if min(fa, fb, fc) < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if maxa >= WEAK_MIN:
        return 'CARRIER-DRIFT'
    if maxb >= ONSET_FLIP and maxc >= WEAK_MIN:
        return 'COMPETITION-KEY'
    if maxb >= WEAK_MIN and maxc >= WEAK_MIN:
        return 'COMPETITION-PARTIAL'
    if maxc >= WEAK_MIN:
        return 'BINDING-KEY'
    if maxb >= ONSET_FLIP:
        return 'ANOMALY-B-ONLY'
    return 'CARRY-ABSENT-GENERAL'


def report(vname, arms, smoke):
    msgs = {
        'COMPETITION-KEY':
            ('COMPETITION-KEY（E2）：修正机器下去除颜色竞争（B）恢复承载而 A 失败'
             '——竞争性干扰是关键变量（P5m 判决被机器缺陷掩盖）。'),
        'COMPETITION-PARTIAL':
            ('COMPETITION-PARTIAL（E2）：B/C 部分承载——竞争是变量之一。'),
        'BINDING-KEY':
            ('BINDING-KEY（E2）：B 失败而 C 恢复——两对象绑定结构是关键变量。'),
        'ANOMALY-B-ONLY':
            ('ANOMALY-B-ONLY（E2）：仅 B 臂恢复——异常，如实报告。'),
        'CARRY-ABSENT-GENERAL':
            ('CARRY-ABSENT-GENERAL（E2）：修正机器后三臂仍全失败——两对象模板'
             '上质心差族失效成为机器修正后的稳固事实。'),
        'CARRIER-DRIFT':
            ('CARRIER-DRIFT（E2）：修正后 A 臂 flip≥0.1——两对象承载部分恢复，'
             'P5h/P5m 的 0.095 系嵌入注入伪影与真实效应混合，如实并列待解剖。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3877,
                prereg='COLOUR_P5Q_GLM9_CARRIER_RERUN_PREREG_v1.md',
                arms=arms)


def selftest():
    # 1) arm A bit-equal to P5h material (same as P5m check)
    ra_o, _, _ = P5H.gen_twoobj(20, seed=SEED)
    rb_o, _, _ = P5H.gen_twoobj(20, seed=SEED)
    assert [r['prompt'] for r in ra_o] == [r['prompt'] for r in rb_o]
    print('SELFTEST-1 material ok', flush=True)
    # 2) forward_blocks no-op semantics: the audited bug, pinned as regression
    import numpy as np2
    x = np2.zeros((1, 4, 3))
    calls = []
    for b in range(3):
        calls.append((b, b))          # what the buggy scripts did
    assert all(b0 == b1 for b0, b1 in calls)  # documents the no-op
    # forward_blocks itself is imported and its loop is half-open
    import inspect
    src = inspect.getsource(forward_blocks)
    assert 'range(b0, b1)' in src
    print('SELFTEST-2 half-open semantics pinned', flush=True)
    # 3) sanity gate math: identical rows must trip std=0
    H = np2.ones((10, 8))
    assert float(np.std(H, axis=0).max()) == 0.0
    H2 = np2.ones((10, 8)) + np2.arange(10)[:, None] * 1e-3
    assert float(np.std(H2, axis=0).max()) > 0
    print('SELFTEST-3 sanity gate ok', flush=True)
    # 4) verdict tree
    assert verdict_q(1.0, 1.0, 1.0, 0.05, 0.6, 0.7) == 'COMPETITION-KEY'
    assert verdict_q(1.0, 1.0, 1.0, 0.05, 0.3, 0.6) == 'COMPETITION-PARTIAL'
    assert verdict_q(1.0, 1.0, 1.0, 0.05, 0.05, 0.6) == 'BINDING-KEY'
    assert verdict_q(1.0, 1.0, 1.0, 0.05, 0.6, 0.05) == 'ANOMALY-B-ONLY'
    assert verdict_q(1.0, 1.0, 1.0, 0.05, 0.05, 0.05) == \
        'CARRY-ABSENT-GENERAL'
    assert verdict_q(1.0, 1.0, 1.0, 0.2, 0.6, 0.7) == 'CARRIER-DRIFT'
    assert verdict_q(0.5, 1.0, 1.0, 0.05, 0.6, 0.7) == 'MATERIAL-WEAK'
    assert isinstance(report('CARRY-ABSENT-GENERAL', {}, True), dict)
    print('SELFTEST-4 verdict tree ok', flush=True)
    print('P5Q-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = 16 if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        tok = model.tok
        arms = {}
        ra_o, ra_s, ra_p = P5H.gen_twoobj(n, seed=seed)
        arms['A_competition'] = scan_arm(model, ra_o, ra_s, ra_p, tok,
                                         windows, 'A')
        rb_o, rb_s, rb_p = P5M.rows_b(n, seed=seed)
        arms['B_repeated'] = scan_arm(model, rb_o, rb_s, rb_p, tok,
                                      windows, 'B')
        rc_o, rc_s, rc_p = P5M.rows_c(n, tok, seed=seed)
        arms['C_attrless'] = scan_arm(model, rc_o, rc_s, rc_p, tok,
                                      windows, 'C')
        vname = verdict_q(arms['A_competition']['floor'],
                          arms['B_repeated']['floor'],
                          arms['C_attrless']['floor'],
                          arms['A_competition']['max_flip'],
                          arms['B_repeated']['max_flip'],
                          arms['C_attrless']['max_flip'])
        body = report(vname, arms, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: maxA=%.3f maxB=%.3f maxC=%.3f floors=%s' % (
            arms['A_competition']['max_flip'],
            arms['B_repeated']['max_flip'],
            arms['C_attrless']['max_flip'],
            {k: v['floor'] for k, v in arms.items()}), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
