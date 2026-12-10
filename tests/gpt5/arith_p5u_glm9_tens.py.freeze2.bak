# -*- coding: utf-8 -*-
"""P5u (Phase 3881): tens-digit carrier dissection.

Design confound resolved: P5g/P5t used cj = ci + 1 (ones-only
counterfactual). Under flip = argmax==cj, a tens patch cannot be detected
even if tens info IS carried (ci and cj share the tens digit, so a tens
shift suppresses both tokens equally). This phase rebuilds the material
with a TENS-ONLY counterfactual (x+10, pairs (ci, ci+10)) so the tens
class-mean subspace can be tested cleanly.

Arms: TENS at (28, 32, 36); ONES and RAND at L36 as controls.
Carry stratification: ones-carry (units sum >= 10) split, descriptive.

Prereg: ARITH_P5U_GLM9_TENS_PREREG_v1.md (gates frozen).
Verdicts: TENS-CARRIER-PRESENT / TENS-ABSENT-CONFIRMED / TENS-WEAK /
ONES-CONFOUND / RAND-CONFOUND / MATERIAL-WEAK / MACHINERY-FAIL.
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
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402  (FEWSHOT, helpers)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5u_glm9_tens'
SEED = 38671
N = 200
WINDOWS = (28, 32, 36)
SMOKE_WINDOWS = (32,)
SMOKE_N = 24
N_BLOCKS = 40
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
R_RAND = 16
RAND_SEED = 38811


def gen_add_tens(n, seed=SEED):
    """Few-shot addition with tens-only counterfactual (x+10)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(8, 50, n)
    b = rng.integers(8, 50, n)
    c = a + b
    keep = c <= 89                      # ci+10 must stay in the 100 table
    a, b, c = a[keep], b[keep], c[keep]
    a, b, c = a[:n], b[:n], c[:n]
    assert (c <= 89).all()
    orig = [dict(prompt=f'{P5G.FEWSHOT}Question: What is {int(x)} plus '
                         f'{int(y)}? Answer:', ci=int(z), units=int(z) % 10,
                 tens=int(z) // 10, carry=int(x % 10 + y % 10 >= 10),
                 a=int(x), b=int(y))
            for x, y, z in zip(a, b, c)]
    src = [dict(prompt=f'{P5G.FEWSHOT}Question: What is {int(x + 10)} plus '
                         f'{int(y)}? Answer:', ci=int(z + 10))
           for x, y, z in zip(a, b, c)]
    pairs = [dict(i=i, si=i, ci=orig[i]['ci'], cj=orig[i]['ci'] + 10)
             for i in range(len(orig))]
    return orig, src, pairs


def full_scan_fixed(model, rows, src_rows, pairs, tok_arr, windows):
    p_orig = [r['prompt'] for r in rows]
    p_src = [r['prompt'] for r in src_rows]
    tens = [r['tens'] for r in rows]
    units = [r['units'] for r in rows]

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
    return Hw, LG_base_c


def run_arm(model, p_orig, Hw_w, Hout_src, pairs, w, V, tok_arr, LGb_c):
    d_all = [Hout_src[pd['si']] - Hw_w[pd['i']] for pd in pairs]
    cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                         max(np.linalg.norm(d), 1e-12) for d in d_all]))
    D = [V @ (V.T @ d) for d in d_all]
    LG = run_patch_at(model, p_orig, Hw_w, D, 1.0, pairs, w)
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_arr]
        dfs.append(delta_flip(lg, LGb_c[pd['i']], pd['ci'], pd['cj']))
        fls.append(flip_rate(lg, pd['ci'], pd['cj']))
    return dict(flip=round(float(np.mean(fls)), 6),
                med=round(float(np.median(dfs)), 6), cap=round(cap, 4))


def verdict_from(floor_acc, r_max, ones36, t_max):
    if floor_acc < 0.8:
        return 'MATERIAL-WEAK'
    if r_max >= ONSET_FLIP:
        return 'RAND-CONFOUND'
    if ones36 >= ONSET_FLIP:
        return 'ONES-CONFOUND'
    if t_max >= ONSET_FLIP:
        return 'TENS-CARRIER-PRESENT'
    if t_max < WEAK_MIN:
        return 'TENS-ABSENT-CONFIRMED'
    return 'TENS-WEAK'


def report(vname, floor_info, arms, carry_split, smoke):
    msgs = {
        'TENS-CARRIER-PRESENT':
            ('TENS-CARRIER-PRESENT（E2）：tens-only 反事实下十位类子空间承载'
             '（flip≥0.5）——P5t 的 tens=0 系测量设计 artifact（cj=ci+1 下'
             ' tens 信息同压 ci/cj 两 token），十位编码与个位同构，'
             '进位组合/分散编码假说降权。'),
        'TENS-ABSENT-CONFIRMED':
            ('TENS-ABSENT-CONFIRMED（E2）：tens-only 反事实下十位类子空间'
             '仍不承载（flip<0.1）——十位答案不由类均值子空间承载，'
             '进位组合/分散编码成为主候选机制。'),
        'TENS-WEAK': ('TENS-WEAK（E2）：十位部分承载（0.1-0.5），如实并列'
                      '进位分层剖面。'),
        'ONES-CONFOUND': ('ONES-CONFOUND：ones patch 在 tens-only 对下翻转'
                          '——机器/材料异常，判决不进账本。'),
        'RAND-CONFOUND': ('RAND-CONFOUND：随机空间承载——机器异常。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3881, prereg='ARITH_P5U_GLM9_TENS_PREREG_v1.md',
                floor=floor_info, arms=arms, carry_split=carry_split)


def selftest():
    # 1) material: pairs are tens-only, ci+10 within table
    ro, rs, rp = gen_add_tens(30, seed=SEED)
    for pd, r in zip(rp, ro):
        assert pd['cj'] == pd['ci'] + 10 and pd['cj'] <= 99
        assert pd['cj'] % 10 == pd['ci'] % 10       # same ones digit
        assert f'{r["a"] + 10}' in rs[pd['si']]['prompt']
    assert len(ro) == len(rp) >= 20
    print('SELFTEST-1 material ok', flush=True)
    # 2) determinism
    ra, _, _ = gen_add_tens(20, seed=SEED)
    rb, _, _ = gen_add_tens(20, seed=SEED)
    assert [r['prompt'] for r in ra] == [r['prompt'] for r in rb]
    print('SELFTEST-2 determinism ok', flush=True)
    # 3) sanity gate math
    H = np.ones((10, 8))
    assert float(np.std(H, axis=0).max()) == 0.0
    print('SELFTEST-3 sanity gate ok', flush=True)
    # 4) verdict tree
    assert verdict_from(1.0, 0.0, 0.0, 0.7) == 'TENS-CARRIER-PRESENT'
    assert verdict_from(1.0, 0.0, 0.0, 0.05) == 'TENS-ABSENT-CONFIRMED'
    assert verdict_from(1.0, 0.0, 0.0, 0.3) == 'TENS-WEAK'
    assert verdict_from(1.0, 0.0, 0.6, 0.7) == 'ONES-CONFOUND'
    assert verdict_from(1.0, 0.6, 0.0, 0.7) == 'RAND-CONFOUND'
    assert verdict_from(0.5, 0.0, 0.0, 0.7) == 'MATERIAL-WEAK'
    assert isinstance(report('TENS-WEAK', {}, {}, {}, True), dict)
    print('P5U-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = SMOKE_N if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        tok = model.tok
        rows, src_rows, pairs = gen_add_tens(n + 60, seed=seed)
        rows, src_rows, pairs = rows[:n], src_rows[:n], pairs[:n]
        tok_tab, tok_arr = P5G.digit_token_table(model)
        preds, floor_info = P5G.behavioural_floor(model, rows, tok_arr)
        print(f'floor: {floor_info}', flush=True)
        Hw, LGb_c = full_scan_fixed(model, rows, src_rows, pairs, tok_arr,
                                    windows)
        p_orig = [r['prompt'] for r in rows]
        p_src = [r['prompt'] for r in src_rows]
        tens = [r['tens'] for r in rows]

        arms = {}
        for w in windows:
            Hout_src = P5F.forward_src_last(model, p_src, w)
            Vt = colour_space(Hw[w], tens, classes=sorted(set(tens)))
            arms[f'tens_L{w}'] = run_arm(model, p_orig, Hw[w], Hout_src,
                                         pairs, w, Vt, tok_arr, LGb_c)
            print(f'-- L{w} tens: med {arms[f"tens_L{w}"]["med"]:.4f} '
                  f'flip {arms[f"tens_L{w}"]["flip"]:.3f} '
                  f'cap {arms[f"tens_L{w}"]["cap"]:.3f}', flush=True)
        w_ctl = windows[-1]
        Hout_src = P5F.forward_src_last(model, p_src, w_ctl)
        Vo = colour_space(Hw[w_ctl], [r['units'] for r in rows],
                          classes=sorted(set(r['units'] for r in rows)))
        rng = np.random.default_rng(RAND_SEED)
        Q, _ = np.linalg.qr(rng.standard_normal((Hw[w_ctl].shape[1], R_RAND)))
        arms[f'ones_L{w_ctl}'] = run_arm(model, p_orig, Hw[w_ctl], Hout_src,
                                         pairs, w_ctl, Vo, tok_arr, LGb_c)
        arms[f'rand_L{w_ctl}'] = run_arm(model, p_orig, Hw[w_ctl], Hout_src,
                                         pairs, w_ctl, Q, tok_arr, LGb_c)
        print(f'-- L{w_ctl} ones: flip {arms[f"ones_L{w_ctl}"]["flip"]:.3f} '
              f'| rand: flip {arms[f"rand_L{w_ctl}"]["flip"]:.3f}', flush=True)

        t_best_w = max(windows, key=lambda w: arms[f'tens_L{w}']['flip'])
        t_best = arms[f'tens_L{t_best_w}']
        carry = np.array([r['carry'] for r in rows])
        fl_row = []
        # carry split: rerun tens arm at best window and split per row
        Hout_src = P5F.forward_src_last(model, p_src, t_best_w)
        D = [Vt @ (Vt.T @ (Hout_src[pd['si']] - Hw[t_best_w][pd['i']]))
             for pd in pairs]
        LG = run_patch_at(model, p_orig, Hw[t_best_w], D, 1.0, pairs,
                          t_best_w)
        for row, pd in enumerate(pairs):
            lg = LG[row, tok_arr]
            fl_row.append(flip_rate(lg, pd['ci'], pd['cj']))
        fl_row = np.array(fl_row)
        carry_split = {
            'best_window': t_best_w,
            'carry0_flip': round(float(fl_row[carry == 0].mean()), 4) if
            (carry == 0).any() else None,
            'carry1_flip': round(float(fl_row[carry == 1].mean()), 4) if
            (carry == 1).any() else None,
            'n_carry0': int((carry == 0).sum()),
            'n_carry1': int((carry == 1).sum()),
        }
        print(f'-- carry split @L{t_best_w}: {carry_split}', flush=True)

        vname = verdict_from(floor_info['acc'],
                             arms[f'rand_L{w_ctl}']['flip'],
                             arms[f'ones_L{w_ctl}']['flip'],
                             max(arms[f'tens_L{w}']['flip']
                                 for w in windows))
        body = report(vname, floor_info, arms, carry_split, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: tens flips=%s ones{w_ctl}=%.3f rand{w_ctl}=%.3f' % (
            {w: arms[f'tens_L{w}']['flip'] for w in windows},
            arms[f'ones_L{w_ctl}']['flip'],
            arms[f'rand_L{w_ctl}']['flip']), flush=True)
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
