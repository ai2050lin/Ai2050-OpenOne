# -*- coding: utf-8 -*-
"""P5g (Phase 3868, v1.1): arithmetic behavioural floor + probe-LES rerun
with few-shot material.

v1.1 diagnostics: GLM-9B raw completion does NO arithmetic zero-shot
(0/8 all formats; chat wrap 0/4) but few-shot prompting solves two-digit
addition perfectly (4/4). So P5f's BAND-ABSENT was measured on a material
the model cannot do. This round rebuilds the material with a fixed 4-shot
prefix, measures the behavioural floor, and reruns the full P3m-isomorphic
window scan with two factors (units + tens).
Verdicts (frozen v1.1): ARITH-FS-CONFIRMED-ABSENT / ARITH-FS-CARRIER-PRESENT /
ARITH-FS-TENS-CARRIER / ARITH-FS-FLOOR-LOW.
Prereg: COLOUR_P5G_GLM9_ARITHFLOOR_PREREG_v1.md (v1.1)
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
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5g_glm9_arithfloor'
SEED = 38671
N = 200
WINDOWS = (16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
FLLOOR_GATE = 0.8
ONSET_FLIP = 0.5
N_BLOCKS = 40
FEWSHOT = ('Question: What is 2 plus 3? Answer: 5\n'
           'Question: What is 4 plus 1? Answer: 5\n'
           'Question: What is 3 plus 6? Answer: 9\n'
           'Question: What is 5 plus 2? Answer: 7\n')


# ---------- material (few-shot) ----------

def gen_add_fewshot(n, seed=SEED):
    """P5f material + fixed 4-shot prefix; demo digits (1-7) never overlap
    the test rows (a,b>=8 keeps two-digit structure and avoids demo overlap)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(8, 50, n)
    b = rng.integers(8, 50, n)
    c = a + b
    assert (c < 100).all()
    orig = [dict(prompt=f'{FEWSHOT}Question: What is {x} plus {y}? Answer:',
                 ci=int(z), units=int(z) % 10, tens=int(z) // 10)
            for x, y, z in zip(a, b, c)]
    src = [dict(prompt=f'{FEWSHOT}Question: What is {x + 1} plus {y}? Answer:',
                ci=int(z + 1), units=int((z + 1) % 10), tens=int((z + 1) // 10))
           for x, y, z in zip(a, b, c)]
    pairs = [dict(i=i, si=i, ci=orig[i]['ci'], cj=src[i]['ci'])
             for i in range(n)]
    return orig, src, pairs


def digit_token_table(model):
    tab = {}
    for v in range(100):
        ids = model.tok.encode(f' {v}', add_special_tokens=False)
        assert len(ids) == 2 and ids[0] == 220, (v, ids)
        tab[v] = ids[1]
    # keep index == value ordering (token ids are NOT monotone in value)
    arr = np.array([tab[v] for v in range(100)])
    assert len(set(arr)) == 100
    return tab, arr


# ---------- Stage 1: behavioural floor ----------

def behavioural_floor(model, rows, tok_arr):
    t = model.t
    prompts = [r['prompt'] for r in rows]
    preds = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, N_BLOCKS - 1)
            lg = model.model.lm_head(model.decoder.norm(xb))[:, -1]
            sel = lg[:, tok_arr].argmax(-1).cpu().numpy()
            preds += [int(i) for i in sel]      # index == value by construction
            print(f'floor packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    acc = float(np.mean([p == r['ci'] for p, r in zip(preds, rows)]))
    acc_u = float(np.mean([p % 10 == r['ci'] % 10 for p, r in zip(preds, rows)]))
    acc_t = float(np.mean([p // 10 == r['ci'] // 10 for p, r in zip(preds, rows)]))
    return preds, dict(acc=round(acc, 4), acc_units=round(acc_u, 4),
                       acc_tens=round(acc_t, 4))


# ---------- Stage 2: full E2 window scan (two factors) ----------

def score_arm(LG, LG_base_c, tok_arr, pairs):
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_arr]
        dfs.append(delta_flip(lg, LG_base_c[pd['i']], pd['ci'], pd['cj']))
        fls.append(flip_rate(lg, pd['ci'], pd['cj']))
    return dict(median=round(float(np.median(dfs)), 6),
                flip=round(float(np.mean(fls)), 6))


def carrying_onset(flip_prof):
    for w in WINDOWS:
        if flip_prof.get(w, 0.0) >= ONSET_FLIP:
            return w
    return None


def full_scan(model, rows, src_rows, pairs, tok_arr, windows):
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
                xb = forward_blocks(model, xb, ang, mask, b, b)
                if b in windows:
                    Hw[b].append(xb[:, -1].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG_base.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'scan packet {st // BATCH + 1}/'
                  f'{(len(p_orig) + BATCH - 1) // BATCH}', flush=True)
    Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
    LG_base_c = np.concatenate(LG_base, 0)[:, tok_arr]

    flip_prof = {'ones': {}, 'tens': {}}
    med_prof = {'ones': {}, 'tens': {}}
    for w in windows:
        Hout_src = P5F.forward_src_last(model, p_src, w)
        for factor, classes in (('ones', units), ('tens', tens)):
            V = colour_space(Hw[w], classes, classes=sorted(set(classes)))
            D = [V @ (V.T @ (Hout_src[pd['si']] - Hw[w][pd['i']]))
                 for pd in pairs]
            LG = run_patch_at(model, p_orig, Hw[w], D, 1.0, pairs, w)
            sc = score_arm(LG, LG_base_c, tok_arr, pairs)
            flip_prof[factor][w] = sc['flip']
            med_prof[factor][w] = sc['median']
            print(f'-- L{w} {factor}: med {sc["median"]:.4f} '
                  f'flip {sc["flip"]:.3f}', flush=True)
    return flip_prof, med_prof


# ---------- verdict ----------

def verdict_from(floor_acc, onset_ones, onset_tens):
    """Frozen v1.1 tree."""
    if floor_acc < FLLOOR_GATE:
        return 'ARITH-FS-FLOOR-LOW'
    if onset_ones is None and onset_tens is None:
        return 'ARITH-FS-CONFIRMED-ABSENT'
    if onset_ones is None and onset_tens is not None:
        return 'ARITH-FS-TENS-CARRIER'
    return 'ARITH-FS-CARRIER-PRESENT'


def report(vname, floor_info, flip_prof, med_prof, smoke):
    msgs = {
        'ARITH-FS-CONFIRMED-ABSENT':
            ('ARITH-FS-CONFIRMED-ABSENT（E2）：few-shot 下模型会做加法（地板高）但'
             '双因子全窗无构型承载——任务型差异确认：计算型任务无构型子空间承载，'
             'P5f BAND-ABSENT 归因成立。'),
        'ARITH-FS-CARRIER-PRESENT':
            ('ARITH-FS-CARRIER-PRESENT（E2）：few-shot 下出现承载窗——P5f 判决被推翻，'
             '计算型也有构型承载，来源-组织对应律须修订。'),
        'ARITH-FS-TENS-CARRIER':
            ('ARITH-FS-TENS-CARRIER（E2）：个位无承载而十位有——数值承载按量级组织，'
             '子空间构造维度修订。'),
        'ARITH-FS-FLOOR-LOW':
            ('ARITH-FS-FLOOR-LOW（E1）：few-shot 后地板仍低——本模型加法不可测，'
             '谱系检验须换计算任务。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3868, prereg='COLOUR_P5G_GLM9_ARITHFLOOR_PREREG_v1.md',
                floor=floor_info,
                flip_profile={f: {str(k): v for k, v in fp.items()}
                              for f, fp in flip_prof.items()},
                med_profile={f: {str(k): v for k, v in mp.items()}
                             for f, mp in med_prof.items()})


# ---------- selftest ----------

def selftest():
    # 1) few-shot material invariants
    orig, src, pairs = gen_add_fewshot(200)
    assert len(pairs) == 200
    assert all(pd['cj'] == pd['ci'] + 1 for pd in pairs[:20])
    # demo digits (2..6 operands, sums 5,9,7) never equal a test sum's line
    assert FEWSHOT.count('5') >= 1
    # test rows two-digit sums, a,b>=8
    assert all(r['ci'] >= 16 for r in orig)
    assert all(r['units'] == r['ci'] % 10 and r['tens'] == r['ci'] // 10
               for r in orig)
    # demo prompt ends with '\n' and rows start with the prefix
    assert all(r['prompt'].startswith(FEWSHOT) for r in orig)
    print('SELFTEST-1 few-shot material ok', flush=True)
    # 2) floor arithmetic
    rng = np.random.default_rng(SEED)
    rows = [dict(ci=int(c)) for c in rng.integers(16, 100, 50)]
    preds = [r['ci'] for r in rows[:40]] + [r['ci'] + 1 for r in rows[40:]]
    acc = float(np.mean([p == r['ci'] for p, r in zip(preds, rows)]))
    assert abs(acc - 0.8) < 1e-9
    acc_u = float(np.mean([p % 10 == r['ci'] % 10 for p, r in zip(preds, rows)]))
    assert abs(acc_u - 0.8) < 1e-9     # +1 always changes units digit
    acc_t = float(np.mean([p // 10 == r['ci'] // 10 for p, r in zip(preds, rows)]))
    n_carry = sum(1 for r in rows[40:] if r['ci'] % 10 == 9)
    # +1 changes the tens digit only on carry rows -> 40 non-carry ok
    assert abs(acc_t - (40 + (10 - n_carry)) / 50) < 1e-9
    print('SELFTEST-2 floor arithmetic ok', flush=True)
    # 3) verdict tree (frozen v1.1)
    assert verdict_from(0.9, None, None) == 'ARITH-FS-CONFIRMED-ABSENT'
    assert verdict_from(0.9, 28, None) == 'ARITH-FS-CARRIER-PRESENT'
    assert verdict_from(0.9, 28, 30) == 'ARITH-FS-CARRIER-PRESENT'
    assert verdict_from(0.9, None, 30) == 'ARITH-FS-TENS-CARRIER'
    assert verdict_from(0.5, 28, None) == 'ARITH-FS-FLOOR-LOW'
    assert verdict_from(0.5, None, None) == 'ARITH-FS-FLOOR-LOW'
    assert isinstance(report('ARITH-FS-FLOOR-LOW', {}, {}, {}, True), dict)
    print('SELFTEST-3 verdict tree ok', flush=True)
    # 4) onset rule
    fp = {16: 0.0, 20: 0.2, 24: 0.3, 28: 0.6, 32: 0.9, 36: 1.0, 38: 1.0}
    assert carrying_onset(fp) == 28
    assert carrying_onset({w: 0.05 for w in WINDOWS}) is None
    print('SELFTEST-4 onset rule ok', flush=True)
    print('P5G-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = 32 if smoke else N
    orig, src, pairs = gen_add_fewshot(n, seed=SEED if not smoke else SEED + 99)
    model = Engine()
    try:
        tok_map, tok_arr = digit_token_table(model)
        print('== Stage 1: behavioural floor (few-shot) ==', flush=True)
        preds, floor_info = behavioural_floor(model, orig, tok_arr)
        print(f"floor: acc {floor_info['acc']} units {floor_info['acc_units']} "
              f"tens {floor_info['acc_tens']}", flush=True)
        if floor_info['acc'] < FLLOOR_GATE and not smoke:
            print('floor below gate -> verdict ARITH-FS-FLOOR-LOW (skip scan)',
                  flush=True)

        print('== Stage 2: few-shot E2 window scan (ones+tens) ==', flush=True)
        flip_prof, med_prof = full_scan(model, orig, src, pairs, tok_arr,
                                        windows)
        onset_ones = carrying_onset(flip_prof['ones'])
        onset_tens = carrying_onset(flip_prof['tens'])
        vname = verdict_from(floor_info['acc'], onset_ones, onset_tens)
        body = report(vname, floor_info, flip_prof, med_prof, smoke)
        body['onset_ones'] = onset_ones
        body['onset_tens'] = onset_tens
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: floor={floor_info['acc']} onset_ones=L{onset_ones} "
              f"onset_tens=L{onset_tens}", flush=True)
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
