# -*- coding: utf-8 -*-
"""P5ac (Phase 3889): retrieval-domain gate-opening fine-window scan.

P5q arm-A (two-object colour, competition material, seed 38681)
showed carrier flip L24=0 -> L32=0.845 with the interval unresolved.
This phase scans fine windows (24, 26, 28, 29, 30, 31, 32) with the
P5q corrected capture convention and P5y metrics (flip / cap /
lens margin / top1) to test whether the retrieval-domain gate opens
gradually with margin-first kinematics (P5y) or in a step.

Prereg: COLOUR_P5AC_GLM9_ONSET2_PREREG_v1.md (gates frozen).
Verdicts: ONSET-EARLIER / ONSET-STEP / ONSET-GRADUAL /
MATERIAL-WEAK / REPLICATION-DRIFT / MACHINERY-FAIL.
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
import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402  (COLORS)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, flip_rate, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5ac_glm9_onset2'
SEED = 38681
N = 200
SMOKE_N = 24
N_BLOCKS = 40
WINDOWS = (24, 26, 28, 29, 30, 31, 32)
SMOKE_WINDOWS = (24, 32)
ANCHOR32 = 0.845
ANCHOR_TOL = 0.15
STEP_GATE = 0.30
ONSET_GATE = 0.2
FLOOR_GATE = 0.8


def verdict_from(floor_acc, prof):
    f32 = prof['32']['flip']
    if floor_acc < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if abs(f32 - ANCHOR32) > ANCHOR_TOL:
        return 'REPLICATION-DRIFT'
    if prof['24']['flip'] >= ONSET_GATE:
        return 'ONSET-EARLIER'
    wins = sorted(int(k) for k in prof)
    jumps = [(prof[str(wins[i + 1])]['flip'] - prof[str(wins[i])]['flip'],
              wins[i]) for i in range(len(wins) - 1)]
    jmax, _ = max(jumps)
    if jmax >= STEP_GATE:
        return 'ONSET-STEP'
    if f32 >= ONSET_GATE:
        return 'ONSET-GRADUAL'
    return 'ONSET-DEAD'


def report(vname, prof, floor, sanity, smoke):
    msgs = {
        'ONSET-EARLIER':
            ('ONSET-EARLIER（E2）：L24 已有承载——检索域开启早于 P5q 报告值，'
             '需与 P5q 剖面对质。'),
        'ONSET-STEP':
            ('ONSET-STEP（E2）：承载在相邻窗间跳变开启（≥0.30/窗）——检索域'
             '门控开启是离散事件，与算术域 GRADUAL 形成分域差异。'),
        'ONSET-GRADUAL':
            ('ONSET-GRADUAL（E2）：承载多窗渐进上升——开启为连续过程跨域'
             '复现（算术域 P5y 同构），报告首个 flip≥0.2 窗位。'),
        'ONSET-DEAD':
            ('ONSET-DEAD：细窗均无承载但锚窗达标——内部不一致，转机器审计。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：L32 锚（0.845±0.15）未复现——判决不进账本。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK：colour floor<0.8——判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3889, prereg='COLOUR_P5AC_GLM9_ONSET2_PREREG_v1.md',
                floor=floor, capture=sanity, profile=prof)


def lens_colour(Hw, cids, ci_idx, cj_idx, model):
    import torch
    norm_mod = model.decoder.norm
    p = next(norm_mod.parameters())
    xb_t = torch.from_numpy(np.ascontiguousarray(Hw)).to(
        p.device, dtype=p.dtype)
    with model.t.no_grad():
        lg = model.model.lm_head(norm_mod(xb_t))
    lg = lg.detach().cpu().float().numpy()[:, cids]
    margins, top1 = [], []
    for row in range(len(ci_idx)):
        margins.append(float(lg[row, ci_idx[row]] - lg[row, cj_idx[row]]))
        top1.append(int(np.argmax(lg[row]) == ci_idx[row]))
    return dict(margin_med=round(float(np.median(margins)), 4),
                top1_ci=round(float(np.mean(top1)), 4))


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    rows_o, rows_s, pairs = P5H.gen_twoobj(n, seed=SEED)
    model = Engine()
    try:
        tok = model.tok
        p_orig = [r['prompt'] for r in rows_o]
        p_src = [r['prompt'] for r in rows_s]
        ci_idx = [P5C.COLORS.index(r['ci']) for r in rows_o]
        cj_idx = [P5C.COLORS.index(pd['cj']) for pd in pairs]
        cids = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                         for c in P5C.COLORS])

        print('== Pass A: natural capture ==', flush=True)
        Hw = {w: [] for w in windows}
        with model.t.no_grad():
            for st in range(0, len(p_orig), BATCH):
                xb, ang, mask = prepare(model, p_orig[st:st + BATCH])
                for b in range(N_BLOCKS):
                    xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                    if b in windows:
                        Hw[b].append(xb[:, -1].float().cpu().numpy())
        Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}

        sanity = {}
        for w, H in Hw.items():
            sd = float(np.std(H, axis=0).max())
            nm = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{w}'] = dict(std=round(sd, 4), norm=round(nm, 2))
            assert sd > 0 and nm > 5, (w, sd, nm)

        floor = P5H.colour_floor(model, rows_o, tok)
        print(f'floor: {floor}', flush=True)
        f_acc = floor['acc'] if isinstance(floor, dict) else float(floor)

        prof = {}
        for w in windows:
            Hout_src = P5F.forward_src_last(model, p_src, w)
            V = colour_space(Hw[w], ci_idx, classes=sorted(set(ci_idx)))
            d_all = [Hout_src[pd['si']] - Hw[w][pd['i']] for pd in pairs]
            cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                                 max(np.linalg.norm(d), 1e-12)
                                 for d in d_all]))
            D = [V @ (V.T @ d) for d in d_all]
            LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
            fls = [flip_rate(LG[row, cids], ci_idx[row], cj_idx[row])
                   for row in range(len(pairs))]
            lens = lens_colour(Hw[w], cids, ci_idx, cj_idx, model)
            prof[str(w)] = dict(flip=round(float(np.mean(fls)), 6),
                                cap=round(cap, 4), **lens)
            print(f'-- L{w}: flip {prof[str(w)]["flip"]:.3f} '
                  f'cap {cap:.3f} margin {lens["margin_med"]:.3f} '
                  f'top1 {lens["top1_ci"]:.3f}', flush=True)

        vname = verdict_from(f_acc, prof)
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
    # 1) verdict tree (STEP localized at 28->29)
    prof = {'24': dict(flip=0.0), '26': dict(flip=0.05),
            '28': dict(flip=0.10), '29': dict(flip=0.50),
            '30': dict(flip=0.55), '31': dict(flip=0.60),
            '32': dict(flip=0.85)}
    assert verdict_from(0.9, prof) == 'ONSET-STEP'
    # 2) gradual (all adjacent jumps < 0.30)
    prof2 = {'24': dict(flip=0.0), '26': dict(flip=0.05),
             '28': dict(flip=0.15), '29': dict(flip=0.25),
             '30': dict(flip=0.40), '31': dict(flip=0.62),
             '32': dict(flip=0.85)}
    assert verdict_from(0.9, prof2) == 'ONSET-GRADUAL'
    # 3) earlier
    prof3 = dict(prof2, **{'24': dict(flip=0.30)})
    assert verdict_from(0.9, prof3) == 'ONSET-EARLIER'
    # 4) drift / weak floor
    prof4 = dict(prof, **{'32': dict(flip=0.10)})
    assert verdict_from(0.9, prof4) == 'REPLICATION-DRIFT'
    assert verdict_from(0.5, prof) == 'MATERIAL-WEAK'
    # 5) anchor gate ordering: f32 near anchor, no early flip, no step
    #    -> GRADUAL (DELAYED unreachable: f32>=0.695 trips nothing before)
    prof5 = {'24': dict(flip=0.0), '26': dict(flip=0.0),
             '28': dict(flip=0.0), '29': dict(flip=0.0),
             '30': dict(flip=0.0), '31': dict(flip=0.0),
             '32': dict(flip=0.845)}
    assert verdict_from(0.9, prof5) == 'ONSET-STEP'  # jump 0.845 >= gate
    # 6) report shape
    assert isinstance(report('ONSET-GRADUAL', prof, {}, {}, True), dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
