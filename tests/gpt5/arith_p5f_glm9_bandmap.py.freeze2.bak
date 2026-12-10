# -*- coding: utf-8 -*-
"""P5f (Phase 3866): cross-task band mapping in an arithmetic domain.

The L24 triple coincidence (P5c dom peak / P5a neuron jump / P3m carrying
onset) has only been shown on the colour task. This round repeats the
probe-LES pair in a two-digit addition domain:
  E1 (probe): per-block MLP neuron eta^2 w.r.t. the units digit of the sum;
      jump point = argmax_b (real_top[b+1] - real_top[b]) over b in [16,32].
  E2 (LES): P3m-isomorphic subspace patch window scan; carrying onset =
      first window with flip >= 0.5.
Verdicts (frozen): BAND-INVARIANT / BAND-SHIFTED / BAND-ABSENT / BAND-PARTIAL.
Prereg: COLOUR_P5F_GLM9_BANDMAP_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    dose_monotone, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5f_glm9_bandmap'
SEED = 38661
N_MAIN = 200
N_SMOKE = 8
WINDOWS = (8, 12, 16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (20, 38)
N_BLOCKS = 40
JUMP_LO, JUMP_HI = 16, 32          # jump-point search range (inclusive lo)
FLIP_ONSET = 0.5
JUMP_WIN = (22, 26)                # BAND-INVARIANT jump window
ONSET_WIN = (28, 32)               # BAND-INVARIANT onset window


# ---------- material ----------

def gen_add_materials(n, seed=SEED):
    rng = np.random.default_rng(seed)
    a = rng.integers(3, 50, n)
    b = rng.integers(3, 50, n)
    c = a + b
    assert (c < 100).all()
    orig = [dict(prompt=f'Question: What is {x} plus {y}? Answer:',
                 ci=int(z), units=int(z) % 10)
            for x, y, z in zip(a, b, c)]
    src = [dict(prompt=f'Question: What is {x + 1} plus {y}? Answer:',
                ci=int(z + 1), units=int((z + 1) % 10))
           for x, y, z in zip(a, b, c)]
    pairs = [dict(i=i, si=i, ci=orig[i]['ci'], cj=src[i]['ci'])
             for i in range(n)]
    return orig, src, pairs


# ---------- E1 machinery ----------

def real_top_profile(model, rows, labels):
    """Per-block eta^2(labels) top-64 real_top, last position, online (no dump)."""
    t = model.t
    labs = np.array(labels)
    profile = []
    prompts = [r['prompt'] for r in rows]
    n_pkt = (len(prompts) + BATCH - 1) // BATCH
    with t.no_grad():
        for b in range(N_BLOCKS):
            hh_all = []
            for st in range(0, len(prompts), BATCH):
                xb, ang, mask = prepare(model, prompts[st:st + BATCH])
                xb = forward_blocks(model, xb, ang, mask, 0, b)
                with model.block(b) as layer:
                    p_in = layer.post_attention_layernorm(
                        xb + layer.self_attn.o_proj(
                            model.attention(layer, *model.qkv(layer, xb, ang),
                                            mask).reshape_as(xb)))
                    hh = model.mlp_hidden(layer, p_in)
                hh_all.append(hh[:, -1].float().cpu().numpy())
            A = np.concatenate(hh_all, 0)
            e = eta2_vec(A, labs)
            top = np.sort(e)[::-1][:64]
            profile.append(float(top.mean()))
            print(f'E1 block {b + 1}/{N_BLOCKS} real_top={profile[-1]:.4f}',
                  flush=True)
    return np.array(profile)


def eta2_vec(A, labels):
    labs = sorted(set(int(x) for x in labels))
    lut = {v: i for i, v in enumerate(labs)}
    P = np.zeros((len(labels), len(labs)), dtype=np.float32)
    for i, v in enumerate(labels):
        P[i, lut[int(v)]] = 1.0
    T = P.T @ A.astype(np.float64)
    ttot = A.astype(np.float64).sum(0)
    sst = (A.astype(np.float64) ** 2).sum(0) - ttot * ttot / A.shape[0]
    ssb = (T * T / P.sum(0)[:, None]).sum(0) - ttot * ttot / A.shape[0]
    e = np.where(sst > 1e-12, ssb / np.maximum(sst, 1e-30), 0.0)
    return np.clip(e, 0.0, 1.0)


def jump_point(profile):
    """Frozen: argmax_b (real_top[b+1]-real_top[b]) over b in [JUMP_LO, JUMP_HI]."""
    diffs = [(b, profile[b + 1] - profile[b]) for b in range(JUMP_LO, JUMP_HI + 1)]
    b, d = max(diffs, key=lambda t: t[1])
    return b, float(d)


# ---------- E2 machinery ----------

def forward_win_capture(model, prompts, windows):
    """Final logits + per-window last-position block output (P3m protocol)."""
    t = model.t
    Hw = {w: [] for w in windows}
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b)
                if b in windows:
                    Hw[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'win packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return ({w: np.concatenate(v, 0) for w, v in Hw.items()},
            np.concatenate(LG, 0))


def forward_src_last(model, prompts, b):
    t = model.t
    Hout = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, b)
            Hout.append(xb[:, -1].float().cpu().numpy())
    return np.concatenate(Hout, 0)


def score_arm(LG, LG_base_c, tok_tab, pairs):
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_tab]
        dfs.append(delta_flip(lg, LG_base_c[pd['i']], pd['ci'], pd['cj']))
        fls.append(flip_rate(lg, pd['ci'], pd['cj']))
    return dict(median=round(float(np.median(dfs)), 6),
                flip=round(float(np.mean(fls)), 6))


def carrying_onset(flip_prof):
    """Frozen: first window (ascending layer) with flip >= FLIP_ONSET."""
    for w in WINDOWS:
        if flip_prof.get(w, 0.0) >= FLIP_ONSET:
            return w
    return None


# ---------- verdict ----------

def verdict_from(jump_b, jump_d, onset_w, jump_valid=True):
    """Frozen tree. jump_d is the jump size (2x criterion via real_top ratio)."""
    no_jump = (jump_d <= 0.0) or (not jump_valid)
    if no_jump or onset_w is None:
        if no_jump and onset_w is None:
            return 'BAND-ABSENT'
        return 'BAND-PARTIAL'
    j_ok = JUMP_WIN[0] <= jump_b <= JUMP_WIN[1]
    o_ok = ONSET_WIN[0] <= onset_w <= ONSET_WIN[1]
    if j_ok and o_ok:
        return 'BAND-INVARIANT'
    return 'BAND-SHIFTED'


def report(vname, jump_b, jump_d, onset_w, flip_prof, real_top, smoke):
    msgs = {
        'BAND-INVARIANT': ('BAND-INVARIANT（E1+E2）：加法域神经元跃升点与子空间承载起点'
                           '落在颜色域同区间（L22-26 跃升 / L28-32 承载）——L24 三线'
                           '重合是架构性质，层带边界任务不变。'),
        'BAND-SHIFTED': ('BAND-SHIFTED（E1+E2）：加法域跃升与承载都存在但位置不同——'
                         '层带是任务性质，写入-读出边界逐任务测绘。'),
        'BAND-ABSENT': ('BAND-ABSENT（E1+E2）：加法域无神经元跃升或无承载窗——'
                        'probe-LES 对不跨任务成立，颜色域层带为任务特异。'),
        'BAND-PARTIAL': ('BAND-PARTIAL（E1+E2）：跃升/承载其一成立其一缺席，如实并列。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3866, prereg='COLOUR_P5F_GLM9_BANDMAP_PREREG_v1.md',
                jump_point=jump_b, jump_size=jump_d, carrying_onset=onset_w,
                flip_profile={str(k): v for k, v in flip_prof.items()},
                real_top=[round(float(x), 6) for x in real_top])


# ---------- selftest ----------

def selftest():
    # 1) scoring regression (frozen values)
    lg = np.zeros(20); lg[3] = 5.0; lg[7] = 1.0
    lb = np.zeros(20); lb[3] = 2.0; lb[7] = 3.0
    assert abs(delta_flip(lg, lb, 3, 7) - ((1.0 - 5.0) - (3.0 - 2.0))) < 1e-12
    assert flip_rate(np.eye(20)[7], 3, 7) == 1
    assert dose_monotone([1.0, 2.0, 4.0]) and not dose_monotone([1.0, 0.5, 4.0])
    print('SELFTEST-1 scoring regression ok', flush=True)
    # 2) material integrity
    orig, src, pairs = gen_add_materials(200)
    assert len(orig) == len(src) == len(pairs) == 200
    assert all(0 <= p['cj'] <= 99 for p in pairs)
    assert all(0 < p['ci'] < 100 for p in pairs)
    for i, pd in enumerate(pairs[:20]):
        assert pd['cj'] == pd['ci'] + 1
        assert src[i]['prompt'] != orig[i]['prompt']
    # units classes cover >= 8 values (10 classes ideal)
    assert len(set(r['units'] for r in orig)) >= 8
    print('SELFTEST-2 material ok (200 pairs, units classes)', flush=True)
    # 3) eta2 identity: planted block structure -> high eta2, flat -> low
    rng = np.random.default_rng(SEED)
    A = rng.normal(0, 1, (200, 50)).astype(np.float32)
    lab = np.array([r['units'] for r in orig])
    A[:, :8] += lab[:, None] * np.array([2., -1., 1., .5, -1.5, 2.5, -.5, 1.2])
    e = eta2_vec(A, lab)
    assert np.sort(e)[::-1][:8].min() > 0.3
    print('SELFTEST-3 eta2 planted ok', flush=True)
    # 4) jump point: synthetic profile with planted jump at 24
    prof = np.full(N_BLOCKS, 0.20)
    prof[:25] = 0.10
    prof[25:] = 0.32
    b, d = jump_point(prof)
    assert b == 24 and d > 0.15, (b, d)
    prof2 = np.linspace(0.1, 0.4, N_BLOCKS)   # smooth ramp, no jump
    b2, d2 = jump_point(prof2)
    assert d2 < 0.02
    print('SELFTEST-4 jump point ok', flush=True)
    # 5) carrying onset + verdict tree
    fp1 = {8: 0.0, 12: 0.0, 16: 0.05, 20: 0.1, 24: 0.3, 28: 0.6, 32: 0.9, 36: 1.0, 38: 1.0}
    assert carrying_onset(fp1) == 28
    fp2 = {w: 0.2 for w in WINDOWS}
    assert carrying_onset(fp2) is None
    assert verdict_from(24, 0.2, 30, True) == 'BAND-INVARIANT'
    assert verdict_from(18, 0.2, 30, True) == 'BAND-SHIFTED'
    assert verdict_from(24, 0.2, 36, True) == 'BAND-SHIFTED'
    assert verdict_from(24, -0.01, 30, True) == 'BAND-PARTIAL'
    assert verdict_from(18, -0.01, None, True) == 'BAND-ABSENT'
    assert verdict_from(24, 0.5, 30, False) == 'BAND-PARTIAL'
    assert verdict_from(24, 0.5, None, False) == 'BAND-ABSENT'
    assert isinstance(report('BAND-INVARIANT', 24, 0.2, 30, fp1, prof, True), dict)
    print('SELFTEST-5 verdict tree ok', flush=True)
    print('P5F-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = N_SMOKE if smoke else N_MAIN
    orig, src, pairs = gen_add_materials(n)
    model = Engine()
    try:
        # digit token table 0-99 (all single tokens, verified)
        tok_tab = {}
        for v in range(100):
            ids = model.tok.encode(f' {v}', add_special_tokens=False)
            assert len(ids) == 2 and ids[0] == 220, (v, ids)
            tok_tab[v] = ids[1]
        tok_arr = np.array(sorted(tok_tab.values()))
        assert len(set(tok_arr)) == 100

        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        units = [r['units'] for r in orig]

        print('== E1: neuron eta^2 profile ==', flush=True)
        real_top = real_top_profile(model, orig, units)
        jump_b, jump_d = jump_point(real_top)
        jump_valid = bool(real_top[jump_b + 1] >= 2.0 * max(real_top[jump_b], 1e-9))
        print(f'E1: jump point L{jump_b} size {jump_d:.4f} valid2x={jump_valid}',
              flush=True)

        print('== E2: window scan ==', flush=True)
        H_win, LG_base = forward_win_capture(model, p_orig, windows)
        LG_base_c = LG_base[:, tok_arr]
        flip_prof, med_prof = {}, {}
        for w in windows:
            Hout_src = forward_src_last(model, p_src, w)
            V = colour_space(H_win[w], units, classes=sorted(set(units)))
            D = [V @ (V.T @ (Hout_src[pd['si']] - H_win[w][pd['i']]))
                 for pd in pairs]
            LG = run_patch_at(model, p_orig, H_win[w], D, 1.0, pairs, w)
            sc = score_arm(LG, LG_base_c, tok_arr, pairs)
            flip_prof[w] = sc['flip']
            med_prof[w] = sc['median']
            print(f'-- window L{w}: med {sc["median"]:.4f} flip {sc["flip"]:.3f}',
                  flush=True)
        onset_w = carrying_onset(flip_prof)
        print(f'E2: carrying onset L{onset_w}', flush=True)

        # monotonicity check (P3m semantics, on medians of the scanned windows)
        mono = dose_monotone([med_prof[w] for w in windows])
        vname = verdict_from(jump_b, jump_d, onset_w, jump_valid)
        body = report(vname, jump_b, jump_d, onset_w, flip_prof, real_top, smoke)
        body['jump_valid_2x'] = jump_valid
        body['median_profile'] = {str(k): v for k, v in med_prof.items()}
        body['median_monotone'] = bool(mono)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: jump=L{jump_b}({jump_d:.3f}) onset=L{onset_w} mono={mono}",
              flush=True)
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
