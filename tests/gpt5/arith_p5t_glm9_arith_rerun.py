# -*- coding: utf-8 -*-
"""P5t (Phase 3880): corrected-capture rerun of P5g few-shot addition E2.

P5g's E2 verdict (dual-factor seven-window scan, flips <= 0.010) is
invalid-by-bug: capture loop forward_blocks(b, b) is a NO-OP -> token
embeddings. This phase reruns the same protocol with fixed capture
(state AFTER block w, (b, b+1), P3m convention) plus the 3877 sanity
gates, to give BAND-ABSENT its final verdict on the addition domain.

Material: P5G.gen_add_fewshot (4-shot prefix, two-digit addition).
Arms: ones-class and tens-class value subspaces, dose 1.0 probe-LES.
WINDOWS full seven (band-onset question is the point).

Prereg: ARITH_P5T_GLM9_ARITH_RERUN_PREREG_v1.md (gates frozen).
Verdicts: ARITH-CARRIER-PRESENT / ARITH-CARRIER-ABSENT-CORROBORATED /
ARITH-CARRIER-WEAK / MATERIAL-WEAK / MACHINERY-FAIL.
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
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402  (materials + floor)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5t_glm9_arith_rerun'
SEED = 38671
N = 200
WINDOWS = (16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (32,)
SMOKE_N = 24
N_BLOCKS = 40
ONSET_FLIP = 0.5
WEAK_MIN = 0.1


def full_scan_fixed(model, rows, src_rows, pairs, tok_arr, windows):
    """Corrected P5G.full_scan: capture AFTER block w + sanity gates."""
    p_orig = [r['prompt'] for r in rows]
    p_src = [r['prompt'] for r in src_rows]
    units = [r['units'] for r in rows]
    tens = [r['tens'] for r in rows]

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
    LG_base_c = np.concatenate(LG_base, 0)[:, tok_arr]

    for w in windows:
        sd = float(np.std(Hw[w], axis=0).max())
        nm = float(np.linalg.norm(Hw[w], axis=1).mean())
        assert sd > 0, f'rows identical at L{w} -> embedding capture bug'
        assert nm > 5.0, f'||Hw|| {nm} too small at L{w}'
        print(f'-- sanity L{w}: ||H|| {nm:.2f} row-std {sd:.4f}', flush=True)

    flip_prof, med_prof = {}, {}
    for w in windows:
        Hout_src = P5F.forward_src_last(model, p_src, w)
        for factor, classes in (('ones', units), ('tens', tens)):
            V = colour_space(Hw[w], classes, classes=sorted(set(classes)))
            D = [V @ (V.T @ (Hout_src[pd['si']] - Hw[w][pd['i']]))
                 for pd in pairs]
            LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
            sc = P5G.score_arm(LG, LG_base_c, tok_arr, pairs)
            flip_prof[(factor, w)] = sc['flip']
            med_prof[(factor, w)] = sc['median']
            print(f'-- L{w} {factor}: med {sc["median"]:.4f} '
                  f'flip {sc["flip"]:.3f}', flush=True)
    return flip_prof, med_prof


def verdict_from(floor_acc, flips):
    if floor_acc < 0.8:
        return 'MATERIAL-WEAK'
    mx = max(flips.values())
    if mx >= ONSET_FLIP:
        return 'ARITH-CARRIER-PRESENT'
    if mx < WEAK_MIN:
        return 'ARITH-CARRIER-ABSENT-CORROBORATED'
    return 'ARITH-CARRIER-WEAK'


def report(vname, floor_info, flip_prof, med_prof, smoke):
    msgs = {
        'ARITH-CARRIER-PRESENT':
            ('ARITH-CARRIER-PRESENT（E2）：修正捕获后加法域值子空间承载'
             '（flip≥0.5）——BAND-ABSENT 翻案，计算型任务也有构型承载，'
             '「层带=任务结构依赖」主张受挫，承载窗与 onset 如实入账。'),
        'ARITH-CARRIER-ABSENT-CORROBORATED':
            ('ARITH-CARRIER-ABSENT-CORROBORATED（E2）：修正捕获后加法域'
             '值子空间仍不承载（flip<0.1）——P5f/P5g 结论升格为机器修正后'
             '的稳固事实：计算型任务（few-shot 补全通道）无类均值子空间'
             '承载，来源-组织对应律的计算型分支成立。'),
        'ARITH-CARRIER-WEAK':
            ('ARITH-CARRIER-WEAK（E2）：加法域部分承载（0.1-0.5）——'
             '如实并列 onset 与因子差，需 rand 对照细分。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3880, prereg='ARITH_P5T_GLM9_ARITH_RERUN_PREREG_v1.md',
                floor=floor_info,
                flip={f'{f}_L{w}': v for (f, w), v in flip_prof.items()},
                med={f'{f}_L{w}': v for (f, w), v in med_prof.items()})


def selftest():
    # 1) material determinism
    ra, rsa, rpa = P5G.gen_add_fewshot(20, seed=SEED)
    rb, rsb, rpb = P5G.gen_add_fewshot(20, seed=SEED)
    assert [r['prompt'] for r in ra] == [r['prompt'] for r in rb]
    assert [p['ci'] for p in rpa] == [p['ci'] for p in rpb]
    print('SELFTEST-1 material ok', flush=True)
    # 2) units/tens decomposition of ci
    for r in ra[:10]:
        assert r['units'] == r['ci'] % 10 and r['tens'] == r['ci'] // 10
    print('SELFTEST-2 digit classes ok', flush=True)
    # 3) sanity gate math
    H = np.ones((10, 8))
    assert float(np.std(H, axis=0).max()) == 0.0
    print('SELFTEST-3 sanity gate ok', flush=True)
    # 4) verdict tree
    flips = {('ones', w): 0.02 for w in WINDOWS}
    flips.update({('tens', w): 0.02 for w in WINDOWS})
    assert verdict_from(1.0, flips) == 'ARITH-CARRIER-ABSENT-CORROBORATED'
    flips[('ones', 32)] = 0.7
    assert verdict_from(1.0, flips) == 'ARITH-CARRIER-PRESENT'
    flips[('ones', 32)] = 0.3
    assert verdict_from(1.0, flips) == 'ARITH-CARRIER-WEAK'
    assert verdict_from(0.5, flips) == 'MATERIAL-WEAK'
    assert isinstance(report('ARITH-CARRIER-WEAK', {}, {}, {}, True), dict)
    print('P5T-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = SMOKE_N if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        tok = model.tok
        rows, src_rows, pairs = P5G.gen_add_fewshot(n, seed=seed)
        tok_tab, tok_arr = P5G.digit_token_table(model)
        print(f'tok_arr size {len(tok_arr)}', flush=True)
        preds, floor_info = P5G.behavioural_floor(model, rows, tok_arr)
        print(f'floor: {floor_info}', flush=True)
        flips, meds = full_scan_fixed(model, rows, src_rows, pairs, tok_arr,
                                      windows)
        vname = verdict_from(floor_info['acc'], flips)
        body = report(vname, floor_info, flips, meds, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: max flip {max(flips.values()):.3f}', flush=True)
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
