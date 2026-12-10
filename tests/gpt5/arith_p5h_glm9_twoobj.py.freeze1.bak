# -*- coding: utf-8 -*-
"""P5h (Phase 3869): two-object retrieval probe-LES pair.

Source-organisation law test (3866): information-source type predicts readout
organisation. Retrieval instance #2: two-object binding (locate object, then
read attribute). If the carrying window reappears (flip >= 0.5 somewhere),
the law gains a second retrieval instance; if absent, the law is挫 or
two-object binding changes the organisation.
Verdicts (frozen): RETRIEVAL-CARRIER-PRESENT / RETRIEVAL-CARRIER-WEAK /
RETRIEVAL-CARRIER-ABSENT / MATERIAL-WEAK.
Prereg: COLOUR_P5H_GLM9_TWOOBJ_PREREG_v1.md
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
from unaided_colour_p5c_glm9_attn_face import COLORS, SIZES, TEXTURES  # noqa: E402
from unaided_colour_p3n_glm9_planeid import NOUNS  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5h_glm9_twoobj'
SEED = 38681
N = 200
WINDOWS = (16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
FLLOOR_GATE = 0.8
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
N_BLOCKS = 40
FEWSHOT = ('The wug is a red big metal object. Question: What color is the wug? '
           'Answer: red\n'
           'The blick is a green small wood object. Question: What color is the '
           'blick? Answer: green\n'
           'The zib is a yellow large metal object. Question: What color is the '
           'zib? Answer: yellow\n')


def gen_twoobj(n, seed=SEED, fewshot=False):
    rng = np.random.default_rng(seed)
    rows_o, rows_s, pairs = [], [], []
    pre = FEWSHOT if fewshot else ''
    for _ in range(n):
        n1, n2 = rng.choice(len(NOUNS), 2, replace=False)
        n1, n2 = NOUNS[n1], NOUNS[n2]
        c1, c2, c3 = rng.choice(len(COLORS), 3, replace=False)
        c1, c2, c3 = COLORS[c1], COLORS[c2], COLORS[c3]
        s1, s2 = rng.choice(len(SIZES), 2, replace=False)
        s1, s2 = SIZES[s1], SIZES[s2]
        t1, t2 = rng.choice(len(TEXTURES), 2, replace=False)
        t1, t2 = TEXTURES[t1], TEXTURES[t2]
        base = (f'The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c2} '
                f'{s2} {t2} object. Question: What color is the {n2}? Answer:')
        rows_o.append(dict(prompt=pre + base, ci=c2))
        rows_s.append(dict(prompt=pre + base.replace(f'is a {c2} {s2}',
                                                     f'is a {c3} {s2}'),
                           ci=c3))
        pairs.append(dict(i=len(rows_o) - 1, si=len(rows_s) - 1,
                          ci=c2, cj=c3))
    return rows_o, rows_s, pairs


def colour_floor(model, rows, model_tok):
    """One-step argmax over the 11 colour tokens."""
    t = model.t
    cids = [model_tok.encode(' ' + c, add_special_tokens=False) for c in COLORS]
    assert all(len(x) == 1 for x in cids)
    arr = np.array([x[0] for x in cids])
    prompts = [r['prompt'] for r in rows]
    preds = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, N_BLOCKS - 1)
            lg = model.model.lm_head(model.decoder.norm(xb))[:, -1]
            sel = lg[:, arr].argmax(-1).cpu().numpy()
            preds += [COLORS[int(i)] for i in sel]
            print(f'floor packet {st // BATCH + 1}/'
                  f'{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    acc = float(np.mean([p == r['ci'] for p, r in zip(preds, rows)]))
    return round(acc, 4)


def full_scan(model, rows_o, rows_s, pairs, model_tok, windows):
    p_orig = [r['prompt'] for r in rows_o]
    p_src = [r['prompt'] for r in rows_s]
    ci_idx = [COLORS.index(r['ci']) for r in rows_o]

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
    LG_base_c = np.concatenate(LG_base, 0)
    cids = np.array([model_tok.encode(' ' + c, add_special_tokens=False)[0]
                     for c in COLORS])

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


def carrying_onset(flip_prof):
    for w in WINDOWS:
        if flip_prof.get(w, 0.0) >= ONSET_FLIP:
            return w
    return None


def verdict_from(floor_acc, max_flip):
    if floor_acc < FLLOOR_GATE:
        return 'MATERIAL-WEAK'
    if max_flip >= ONSET_FLIP:
        return 'RETRIEVAL-CARRIER-PRESENT'
    if max_flip >= WEAK_MIN:
        return 'RETRIEVAL-CARRIER-WEAK'
    return 'RETRIEVAL-CARRIER-ABSENT'


def report(vname, floor_info, flip_prof, med_prof, fewshot_used, smoke):
    msgs = {
        'RETRIEVAL-CARRIER-PRESENT':
            ('RETRIEVAL-CARRIER-PRESENT（E2）：两对象检索任务出现构型承载窗——检索型'
             '层带第二实例重现，来源-组织对应律 +1。'),
        'RETRIEVAL-CARRIER-WEAK':
            ('RETRIEVAL-CARRIER-WEAK（E2）：部分承载（max flip 0.1-0.5）——绑定结构'
             '复杂化后承载变弱，如实并列。'),
        'RETRIEVAL-CARRIER-ABSENT':
            ('RETRIEVAL-CARRIER-ABSENT（E2）：地板高但全窗无承载——来源-组织对应律'
             '受挫或两对象绑定改变组织方式，须进一步解剖。'),
        'MATERIAL-WEAK':
            ('MATERIAL-WEAK（E1）：行为地板低（含 few-shot 重试）——材料无效，'
             '判决不进入理论账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3869, prereg='COLOUR_P5H_GLM9_TWOOBJ_PREREG_v1.md',
                floor=floor_info, fewshot_used=fewshot_used,
                flip_profile={str(k): v for k, v in flip_prof.items()},
                med_profile={str(k): v for k, v in med_prof.items()})


def selftest():
    # 1) material invariants
    orig, src, pairs = gen_twoobj(200)
    assert len(pairs) == 200
    for o, s, pd in list(zip(orig, src, pairs))[:20]:
        assert o['ci'] in COLORS and s['ci'] in COLORS
        assert pd['cj'] != pd['ci'] and pd['ci'] != src[pd['si']]['ci']
        # replacement only touches the c2 word (unique in the base prompt)
        assert s['prompt'] == o['prompt'].replace(f'is a {o["ci"]} {pd["ci"]}',
                                                  f'is a {pd["cj"]} {pd["ci"]}') or \
            o['prompt'].count(f'is a {o["ci"]} ') == 1
        assert o['prompt'].count(o['ci']) == 1
        assert o['prompt'].find(o['ci']) < o['prompt'].find('Question:')
    # all prompts parse: two nouns, answer asked about n2
    import re
    for o, pd in list(zip(orig, pairs))[:20]:
        m = re.findall(r'The (\w+) is a (\w+) (\w+) (\w+) object\.', o['prompt'])
        assert len(m) == 2
        n2 = o['prompt'].split('What color is the ')[1].split('?')[0]
        assert m[1][0] == n2
    print('SELFTEST-1 material ok', flush=True)
    # 2) few-shot variant
    orig2, src2, pairs2 = gen_twoobj(8, seed=SEED + 1, fewshot=True)
    assert all(r['prompt'].startswith(FEWSHOT) for r in orig2)
    print('SELFTEST-2 few-shot variant ok', flush=True)
    # 3) verdict tree
    assert verdict_from(0.9, 0.6) == 'RETRIEVAL-CARRIER-PRESENT'
    assert verdict_from(0.9, 0.3) == 'RETRIEVAL-CARRIER-WEAK'
    assert verdict_from(0.9, 0.05) == 'RETRIEVAL-CARRIER-ABSENT'
    assert verdict_from(0.4, 0.6) == 'MATERIAL-WEAK'
    assert isinstance(report('MATERIAL-WEAK', {}, {}, {}, True, True), dict)
    print('SELFTEST-3 verdict tree ok', flush=True)
    # 4) onset
    fp = {16: 0.0, 20: 0.1, 24: 0.3, 28: 0.6, 32: 0.9, 36: 1.0, 38: 1.0}
    assert carrying_onset(fp) == 28
    print('SELFTEST-4 onset ok', flush=True)
    print('P5H-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = 16 if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        floor_info, fewshot_used = {}, False
        orig, src, pairs = gen_twoobj(n, seed=seed, fewshot=False)
        f0 = colour_floor(model, orig, model.tok)
        floor_info['zero_shot'] = f0
        print(f'floor zero-shot: {f0}', flush=True)
        if f0 < FLLOOR_GATE:
            print('floor < gate -> few-shot retry', flush=True)
            orig, src, pairs = gen_twoobj(n, seed=seed, fewshot=True)
            f1 = colour_floor(model, orig, model.tok)
            floor_info['few_shot'] = f1
            fewshot_used = True
            print(f'floor few-shot: {f1}', flush=True)
            f_use = f1
        else:
            f_use = f0

        print('== E2 window scan ==', flush=True)
        flip_prof, med_prof = full_scan(model, orig, src, pairs, model.tok,
                                        windows)
        onset = carrying_onset(flip_prof)
        vname = verdict_from(f_use, max(flip_prof.values()))
        body = report(vname, floor_info, flip_prof, med_prof, fewshot_used,
                      smoke)
        body['carrying_onset'] = onset
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: floor={f_use} onset=L{onset} "
              f"max_flip={max(flip_prof.values())}", flush=True)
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
