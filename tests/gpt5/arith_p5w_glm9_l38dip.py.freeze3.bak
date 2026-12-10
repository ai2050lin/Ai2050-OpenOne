# -*- coding: utf-8 -*-
"""P5w (Phase 3883): L38 dip dissection -- readout handoff vs subspace
instability.

P5t observed the ones carrier drops L36 0.875 -> L38 0.435. Two candidate
mechanisms: (a) handoff -- by L38 the answer is already being read out and
patching class-space deltas conflicts with formed logits; (b) the class
mean subspace itself destabilizes (cap drops).

Method: fine windows (32, 34, 36, 37, 38), ones factor flip+cap profile
plus per-window logit lens (margin lg[ci]-lg[cj], top1==ci share).

Prereg: ARITH_P5W_GLM9_L38DIP_PREREG_v1.md (gates frozen).
Verdicts: HANDOFF-SUPPORTED / SUBSPACE-UNSTABLE / DIP-MIXED /
HANDOFF-ABSENT / MATERIAL-WEAK / MACHINERY-FAIL.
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
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402  (materials)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5w_glm9_l38dip'
SEED = 38671
N = 200
WINDOWS = (32, 34, 36, 37, 38)
SMOKE_WINDOWS = (32, 38)
SMOKE_N = 24
N_BLOCKS = 40
DROP_GATE = 0.2
NO_DROP_GATE = 0.05
CAP_STABLE = 0.8


def lens_stats(Hw_w, tok_arr, pairs, model):
    """Per-window logit lens: full table logits + median margin lg[ci]-lg[cj]
    and top1==ci share."""
    import torch
    norm_mod = model.decoder.norm
    p = next(norm_mod.parameters())
    xb_t = torch.from_numpy(np.ascontiguousarray(Hw_w)).to(
        p.device, dtype=p.dtype)
    with model.t.no_grad():
        lg = model.model.lm_head(norm_mod(xb_t))
    lg = lg.detach().cpu().float().numpy()[:, tok_arr]
    margins, top1 = [], []
    for row, pd in enumerate(pairs):
        margins.append(float(lg[row, pd['ci']] - lg[row, pd['cj']]))
        top1.append(int(np.argmax(lg[row]) == pd['ci']))
    stats = dict(margin_med=round(float(np.median(margins)), 4),
                 top1_ci=round(float(np.mean(top1)), 4))
    return stats, lg


def full_scan_fixed(model, rows, src_rows, pairs, tok_arr, windows):
    p_orig = [r['prompt'] for r in rows]
    units = [r['units'] for r in rows]
    Hw = {w: [] for w in windows}
    with model.t.no_grad():
        for st in range(0, len(p_orig), BATCH):
            xb, ang, mask = prepare(model, p_orig[st:st + BATCH])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in windows:
                    Hw[b].append(xb[:, -1].float().cpu().numpy())
            print(f'scan packet {st // BATCH + 1}/'
                  f'{(len(p_orig) + BATCH - 1) // BATCH}', flush=True)
    Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
    for w in windows:
        sd = float(np.std(Hw[w], axis=0).max())
        nm = float(np.linalg.norm(Hw[w], axis=1).mean())
        assert sd > 0, f'rows identical at L{w} -> embedding capture bug'
        assert nm > 5.0, f'||Hw|| {nm} too small at L{w}'
        print(f'-- sanity L{w}: ||H|| {nm:.2f} row-std {sd:.4f}', flush=True)
    return Hw, units, p_orig


def verdict_from(flip36, flip38, cap36, cap38, marg36, marg38):
    if flip36 - flip38 < NO_DROP_GATE:
        return 'HANDOFF-ABSENT'
    drop = flip36 - flip38
    if drop >= DROP_GATE and cap38 >= CAP_STABLE * cap36 \
            and marg38 >= marg36:
        return 'HANDOFF-SUPPORTED'
    if drop >= DROP_GATE and cap38 < CAP_STABLE * cap36:
        return 'SUBSPACE-UNSTABLE'
    return 'DIP-MIXED'


def report(vname, floor_info, prof, smoke):
    msgs = {
        'HANDOFF-SUPPORTED':
            ('HANDOFF-SUPPORTED（E1+E2）：L38 flip 回落而 cap 稳定、lens 上升'
             '——读出交棒证实：答案在 L36-38 间已进入读出流，类子空间仍在但'
             ' patch 与成形 logits 冲突；承载窗的 L38 回落是读出阶段切换，'
             '非编码消失。'),
        'SUBSPACE-UNSTABLE':
            ('SUBSPACE-UNSTABLE（E2）：L38 flip 回落伴随 cap 下降——'
             '类均值子空间本身失稳，读出交棒假说降权。'),
        'DIP-MIXED': ('DIP-MIXED：两种成分并存或幅度未达门，如实并列剖面。'),
        'HANDOFF-ABSENT':
            ('HANDOFF-ABSENT：L38 回落未复现（flip 差<0.05）——P5t 观察系'
             '子集/测量波动，承载窗持续到 L38。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3883, prereg='ARITH_P5W_GLM9_L38DIP_PREREG_v1.md',
                floor=floor_info, profile=prof)


def selftest():
    # 1) material determinism (P5t/P5g seed family)
    ra, _, _ = P5G.gen_add_fewshot(20, seed=SEED)
    rb, _, _ = P5G.gen_add_fewshot(20, seed=SEED)
    assert [r['prompt'] for r in ra] == [r['prompt'] for r in rb]
    print('SELFTEST-1 material ok', flush=True)
    # 2) sanity gate math
    H = np.ones((10, 8))
    assert float(np.std(H, axis=0).max()) == 0.0
    print('SELFTEST-2 sanity gate ok', flush=True)
    # 3) verdict tree
    assert verdict_from(0.9, 0.5, 0.4, 0.4, 1.0, 1.5) == 'HANDOFF-SUPPORTED'
    assert verdict_from(0.9, 0.5, 0.4, 0.2, 2.0, 1.0) == 'SUBSPACE-UNSTABLE'
    assert verdict_from(0.9, 0.88, 0.4, 0.4, 1.0, 1.0) == 'HANDOFF-ABSENT'
    assert verdict_from(0.9, 0.5, 0.4, 0.4, 1.5, 1.0) == 'DIP-MIXED'
    assert isinstance(report('DIP-MIXED', {}, {}, True), dict)
    print('P5W-SELFTEST-OK', flush=True)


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
        preds, floor_info = P5G.behavioural_floor(model, rows, tok_arr)
        print(f'floor: {floor_info}', flush=True)
        Hw, units, p_orig = full_scan_fixed(model, rows, src_rows, pairs,
                                            tok_arr, windows)
        p_src = [r['prompt'] for r in src_rows]

        prof = {}
        flip_v, cap_v, med_v = {}, {}, {}
        for w in windows:
            V = colour_space(Hw[w], units, classes=sorted(set(units)))
            # per-window source capture (P5t/P5q/P5s convention)
            Hout_src = P5F.forward_src_last(model, p_src, w)
            d_all = [Hout_src[pd['si']] - Hw[w][pd['i']] for pd in pairs]
            cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                                 max(np.linalg.norm(d), 1e-12)
                                 for d in d_all]))
            D = [V @ (V.T @ d) for d in d_all]
            lens, lg_base = lens_stats(Hw[w], tok_arr, pairs, model)
            LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
            fls, dfs = [], []
            for row, pd in enumerate(pairs):
                lg = LG[row, tok_arr]
                dfs.append(delta_flip(lg, lg_base[row], pd['ci'], pd['cj']))
                fls.append(flip_rate(lg, pd['ci'], pd['cj']))
            flip_v[w] = round(float(np.mean(fls)), 6)
            cap_v[w] = round(cap, 4)
            med_v[w] = round(float(np.median(dfs)), 6)
            prof[str(w)] = dict(flip=flip_v[w], cap=cap_v[w],
                                med=med_v[w], **lens)
            print(f'-- L{w}: flip {flip_v[w]:.3f} cap {cap_v[w]:.3f} '
                  f'med {med_v[w]:.3f} margin {lens["margin_med"]:.3f} '
                  f'top1 {lens["top1_ci"]:.3f}', flush=True)

        w36 = max(w for w in windows if w <= 36)
        w38 = max(windows)
        vname = verdict_from(flip_v[w36], flip_v[w38], cap_v[w36],
                             cap_v[w38], prof[str(w36)]['margin_med'],
                             prof[str(w38)]['margin_med'])
        body = report(vname, floor_info, prof, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: flips={flip_v} caps={cap_v}', flush=True)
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
