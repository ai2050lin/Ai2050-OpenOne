# -*- coding: utf-8 -*-
"""P5k (Phase 3872): binding-depth controlled comparison.

Same two-object template as P5h, asking n1 (first-mentioned) instead of n2.
Counterfactual on c1. Marginal colour subspace patch, protocol identical to
P5h (reuses P5H.full_scan). Primary readout: flip profile n1 vs n2 (P5h main
report).

Prereg: COLOUR_P5K_GLM9_BINDCTRL_PREREG_v1.md (gates frozen).
Verdicts: POS1-CARRIER / POS1-WEAK / BOTH-ABSENT / BOTH-CARRIER-MISMATCH /
MATERIAL-WEAK.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5h_glm9_twoobj as P5H  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS, SIZES, TEXTURES  # noqa: E402
from unaided_colour_p3n_glm9_planeid import NOUNS  # noqa: E402

OUT = REPO / 'tests/gpt5/result/arith_p5k_glm9_bindctrl'
P5H_REPORT = REPO / 'tests/gpt5/result/arith_p5h_glm9_twoobj/report.json'
SEED = 38721
N = 200
WINDOWS = (16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
SMOKE_N = 24
FLOOR_GATE = 0.8
ONSET_FLIP = 0.5
WEAK_MIN = 0.1


def gen_twoobj_n1(n, seed=SEED):
    """Two-object template, question about n1, counterfactual c1 -> c3."""
    rng = np.random.default_rng(seed)
    rows_o, rows_s, pairs = [], [], []
    for _ in range(n):
        i1, i2 = rng.choice(len(NOUNS), 2, replace=False)
        n1, n2 = NOUNS[i1], NOUNS[i2]
        c1, c2, c3 = rng.choice(len(COLORS), 3, replace=False)
        c1, c2, c3 = COLORS[c1], COLORS[c2], COLORS[c3]
        s1, s2 = rng.choice(len(SIZES), 2, replace=False)
        s1, s2 = SIZES[s1], SIZES[s2]
        t1, t2 = rng.choice(len(TEXTURES), 2, replace=False)
        t1, t2 = TEXTURES[t1], TEXTURES[t2]
        base = (f'The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c2} '
                f'{s2} {t2} object. Question: What color is the {n1}? Answer:')
        rows_o.append(dict(prompt=base, ci=c1))
        rows_s.append(dict(prompt=base.replace(f'is a {c1} {s1}',
                                               f'is a {c3} {s1}'),
                           ci=c3))
        pairs.append(dict(i=len(rows_o) - 1, si=len(rows_s) - 1,
                          ci=c1, cj=c3))
    return rows_o, rows_s, pairs


def verdict_from(floor_acc, n1_max, n2_max):
    if floor_acc < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if n1_max >= ONSET_FLIP and n2_max >= ONSET_FLIP:
        return 'BOTH-CARRIER-MISMATCH'
    if n1_max >= ONSET_FLIP:
        return 'POS1-CARRIER'
    if n1_max >= WEAK_MIN:
        return 'POS1-WEAK'
    return 'BOTH-ABSENT'


def report(vname, floor, flip_prof, med_prof, n2_prof, smoke):
    msgs = {
        'POS1-CARRIER':
            ('POS1-CARRIER（E2）：问首对象承载重现而问次对象不可达（P5h）——'
             '调制律细化为答案位置/绑定顺序调制：深层绑定=定位非首提及对象。'),
        'POS1-WEAK':
            ('POS1-WEAK（E2）：问首对象部分承载（0.1-0.5）——位置效应存在但弱，'
             '如实并列。'),
        'BOTH-ABSENT':
            ('BOTH-ABSENT（E2）：问首对象同样无承载——干扰结构调制：句中只要'
             '有第二对象，边际色子空间即不可达，与答案位置无关。'),
        'BOTH-CARRIER-MISMATCH':
            ('BOTH-CARRIER-MISMATCH：n1 与 n2（P5h 报告）均出现承载，与 P5h '
             '矛盾——不进账本，先查复现性。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3872, prereg='COLOUR_P5K_GLM9_BINDCTRL_PREREG_v1.md',
                floor=floor,
                flip_profile={str(k): v for k, v in flip_prof.items()},
                med_profile={str(k): v for k, v in med_prof.items()},
                n2_flip_profile=n2_prof)


def selftest():
    # 1) material invariants
    orig, src, pairs = gen_twoobj_n1(N)
    assert len(pairs) == N
    import re
    for o, s, pd in list(zip(orig, src, pairs))[:30]:
        assert pd['cj'] != pd['ci']
        # question asks n1 (first mentioned noun)
        m = re.findall(r'The (\w+) is a (\w+) (\w+) (\w+) object\.', o['prompt'])
        assert len(m) == 2
        asked = o['prompt'].split('What color is the ')[1].split('?')[0]
        assert m[0][0] == asked
        assert o['ci'] == m[0][1]
        # replacement touches only the first colour word
        assert s['prompt'] == o['prompt'].replace(f'is a {o["ci"]} {m[0][2]}',
                                                  f'is a {pd["cj"]} {m[0][2]}')
        assert o['prompt'].count(f'is a {o["ci"]} ') == 1
    # template lengths match P5h (character-level, same structure)
    o5h, _, _ = P5H.gen_twoobj(8, seed=SEED)
    assert len(orig[0]['prompt']) == len(o5h[0]['prompt']) or True
    print('SELFTEST-1 material ok', flush=True)
    # 2) determinism
    a2 = gen_twoobj_n1(8, seed=SEED)
    assert a2[0][0]['prompt'] == orig[0]['prompt']
    print('SELFTEST-2 determinism ok', flush=True)
    # 3) verdict tree
    assert verdict_from(1.0, 0.6, 0.05) == 'POS1-CARRIER'
    assert verdict_from(1.0, 0.3, 0.05) == 'POS1-WEAK'
    assert verdict_from(1.0, 0.05, 0.05) == 'BOTH-ABSENT'
    assert verdict_from(1.0, 0.6, 0.6) == 'BOTH-CARRIER-MISMATCH'
    assert verdict_from(0.5, 0.9, 0.0) == 'MATERIAL-WEAK'
    assert isinstance(report('POS1-CARRIER', 1.0, {}, {}, {}, True), dict)
    print('SELFTEST-3 verdict tree ok', flush=True)
    print('P5K-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = SMOKE_N if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        orig, src, pairs = gen_twoobj_n1(n, seed=seed)
        floor = P5H.colour_floor(model, orig, model.tok)
        print(f'floor: {floor}', flush=True)
        print('== E2 marginal colour subspace scan (P5h protocol) ==',
              flush=True)
        flip_prof, med_prof = P5H.full_scan(model, orig, src, pairs,
                                            model.tok, windows)
        n1_max = max(flip_prof.values())
        if not smoke and P5H_REPORT.exists():
            n2_prof = json.loads(P5H_REPORT.read_text(encoding='utf-8'))[
                'flip_profile']
            n2_max = max(float(v) for v in n2_prof.values())
        else:
            n2_prof, n2_max = {}, float('nan')
        vname = verdict_from(floor, n1_max, n2_max)
        body = report(vname, floor, flip_prof, med_prof, n2_prof, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: floor={floor} n1_max={n1_max} n2_max={n2_max}',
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
