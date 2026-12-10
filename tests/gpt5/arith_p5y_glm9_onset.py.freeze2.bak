# -*- coding: utf-8 -*-
"""P5y (Phase 3885): gate-opening kinematics -- fine-window ones-carrier
onset scan L26-L32 on few-shot addition (P5t/P5w material seed 38671).
Per-window: patch flip + cap + logit-lens margin/top1.

Prereg: ARITH_P5Y_GLM9_ONSET_PREREG_v1.md (gates frozen).
Verdicts: ONSET-EARLIER / ONSET-STEP / ONSET-GRADUAL / ONSET-DELAYED /
REPLICATION-DRIFT / MACHINERY-FAIL.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F  # noqa: E402
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, flip_rate, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5y_glm9_onset'
SEED = 38671
N = 200
SMOKE_N = 24
N_BLOCKS = 40
WINDOWS = (26, 28, 29, 30, 31, 32)
SMOKE_WINDOWS = (26, 32)
ANCHOR32 = 0.550
ANCHOR_TOL = 0.15
STEP_GATE = 0.30
ONSET_GATE = 0.2


def verdict_from(prof):
    f32 = prof['32']['flip']
    if abs(f32 - ANCHOR32) > ANCHOR_TOL:
        return 'REPLICATION-DRIFT'
    if prof['26']['flip'] >= ONSET_GATE:
        return 'ONSET-EARLIER'
    wins = sorted(int(k) for k in prof)
    jumps = [(prof[str(wins[i + 1])]['flip'] - prof[str(wins[i])]['flip'],
              wins[i]) for i in range(len(wins) - 1)]
    jmax, w_at = max(jumps)
    if jmax >= STEP_GATE:
        return 'ONSET-STEP'
    if f32 >= ONSET_GATE:
        return 'ONSET-GRADUAL'
    return 'ONSET-DELAYED'


def report(vname, prof, floor, sanity, smoke):
    msgs = {
        'ONSET-STEP':
            ('ONSET-STEP（E2）：承载在相邻窗间跳变开启（≥0.30/窗）——门控开启'
             '是离散事件而非渐变；报告跳变窗位。'),
        'ONSET-EARLIER':
            ('ONSET-EARLIER：L26 已有承载——开启早于预期窗段，与检索域'
             ' L24-L32 剖面对齐（需与 P5q 复核）。'),
        'ONSET-GRADUAL':
            ('ONSET-GRADUAL：承载多窗渐进上升——门控开启是连续过程，'
             '报告首个 flip≥0.2 窗位。'),
        'ONSET-DELAYED':
            ('ONSET-DELAYED：细窗均无承载但锚窗达标——内部不一致，'
             '转机器审计。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：L32 锚（0.550±0.15）未复现——判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3885, prereg='ARITH_P5Y_GLM9_ONSET_PREREG_v1.md',
                floor=floor, capture=sanity, profile=prof)


def lens_of(Hw, tok_arr, pairs, model):
    import torch
    norm_mod = model.decoder.norm
    p = next(norm_mod.parameters())
    xb_t = torch.from_numpy(np.ascontiguousarray(Hw)).to(
        p.device, dtype=p.dtype)
    with model.t.no_grad():
        lg = model.model.lm_head(norm_mod(xb_t))
    lg = lg.detach().cpu().float().numpy()[:, tok_arr]
    margins, top1 = [], []
    for row, pd in enumerate(pairs):
        margins.append(float(lg[row, pd['ci']] - lg[row, pd['cj']]))
        top1.append(int(np.argmax(lg[row]) == pd['ci']))
    return dict(margin_med=round(float(np.median(margins)), 4),
                top1_ci=round(float(np.mean(top1)), 4))


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    rows, src_rows, pairs = P5G.gen_add_fewshot(n, seed=SEED)
    model = Engine()
    try:
        tok_tab, tok_arr = P5G.digit_token_table(model)
        p_orig = [r['prompt'] for r in rows]
        p_src = [r['prompt'] for r in src_rows]

        print('== Pass A: natural capture ==', flush=True)
        Hw = {w: [] for w in windows}
        LG_nat = []
        with model.t.no_grad():
            for st in range(0, len(p_orig), BATCH):
                xb, ang, mask = prepare(model, p_orig[st:st + BATCH])
                for b in range(N_BLOCKS):
                    xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                    if b in windows:
                        Hw[b].append(xb[:, -1].float().cpu().numpy())
                lg = model.model.lm_head(model.decoder.norm(xb))
                LG_nat.append(lg[:, -1].detach().cpu().float().numpy())
        Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
        LG_nat = np.concatenate(LG_nat, 0)

        sanity = {}
        for w, H in Hw.items():
            std = float(H.std(axis=0).mean())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(std, 4), norm=round(nn, 2))
            assert std > 0 and nn > 5, (w, std, nn)

        ok = [int(np.argmax(LG_nat[i, tok_arr]) == rows[i]['ci'])
              for i in range(len(rows))]
        floor = dict(acc=round(float(np.mean(ok)), 4))
        print(f'floor: acc={floor["acc"]:.4f}', flush=True)

        units = [r['units'] for r in rows]
        prof = {}
        for w in windows:
            V = colour_space(Hw[w], units, classes=sorted(set(units)))
            Hout = P5F.forward_src_last(model, p_src, w)
            d_all = [Hout[pd['si']] - Hw[w][pd['i']] for pd in pairs]
            cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                                 max(np.linalg.norm(d), 1e-12)
                                 for d in d_all]))
            D = [V @ (V.T @ d) for d in d_all]
            LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
            fls = [flip_rate(LG[row, tok_arr], pd['ci'], pd['cj'])
                   for row, pd in enumerate(pairs)]
            lens = lens_of(Hw[w], tok_arr, pairs, model)
            prof[str(w)] = dict(flip=round(float(np.mean(fls)), 6),
                                cap=round(cap, 4), **lens)
            print(f'-- L{w}: flip {prof[str(w)]["flip"]:.3f} '
                  f'cap {cap:.3f} margin {lens["margin_med"]:.3f} '
                  f'top1 {lens["top1_ci"]:.3f}', flush=True)

        vname = verdict_from(prof)
        body = report(vname, prof, floor, sanity, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: flips=%s', flush=True)
        print({k: v['flip'] for k, v in prof.items()}, flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    # 1) verdict tree (jump at 29->30 localized)
    prof = {'26': dict(flip=0.0), '28': dict(flip=0.05),
            '29': dict(flip=0.10), '30': dict(flip=0.50),
            '31': dict(flip=0.55), '32': dict(flip=0.55)}
    assert verdict_from(prof) == 'ONSET-STEP'
    # 2) gradual
    prof2 = {'26': dict(flip=0.0), '28': dict(flip=0.05),
             '29': dict(flip=0.10), '30': dict(flip=0.15),
             '31': dict(flip=0.25), '32': dict(flip=0.50)}
    assert verdict_from(prof2) == 'ONSET-GRADUAL'
    # 3) earlier
    prof3 = dict(prof2, **{'26': dict(flip=0.30)})
    assert verdict_from(prof3) == 'ONSET-EARLIER'
    # 4) drift
    prof4 = dict(prof, **{'32': dict(flip=0.10)})
    assert verdict_from(prof4) == 'REPLICATION-DRIFT'
    # 5) jump into L32 window is ONSET-STEP at w*=32 (DELAYED unreachable:
    #    f32>=0.40 with f31<0.2 always gives jump>=0.30)
    prof5 = {'26': dict(flip=0.0), '28': dict(flip=0.0),
             '29': dict(flip=0.0), '30': dict(flip=0.0),
             '31': dict(flip=0.0), '32': dict(flip=0.55)}
    assert verdict_from(prof5) == 'ONSET-STEP'
    assert isinstance(report('ONSET-STEP', prof, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
