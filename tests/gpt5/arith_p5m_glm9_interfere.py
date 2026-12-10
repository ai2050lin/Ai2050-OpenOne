# -*- coding: utf-8 -*-
"""P5m (Phase 3874): interference minimal pairs -- is competitive interference
the key variable behind the P5h two-object carrying failure?

Arms (one rng stream, perfectly paired, P5h seed 38681):
  A COMPETITION: P5h replica (distractor colour distinct from answer colour).
  B REPEATED:    distractor colour == answer colour (no colour competition).
  C ATTRLESS:    distractor loses all attribute words (length-matched filler).

Method: P5H.full_scan probe-LES per arm (colour_space centroid SVD, src delta
projection, dose-1.0 patch), windows (16,20,24,28,32,36,38), N=200.
Prereg: COLOUR_P5M_GLM9_INTERFERE_PREREG_v1.md (gates frozen).
Verdicts: COMPETITION-KEY / COMPETITION-PARTIAL / BINDING-KEY /
ANOMALY-B-ONLY / CARRY-ABSENT-GENERAL / REPLICATION-DRIFT / MATERIAL-WEAK.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (full_scan, colour_floor)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS, SIZES, TEXTURES  # noqa: E402
from unaided_colour_p3n_glm9_planeid import NOUNS  # noqa: E402

OUT = REPO / 'tests/gpt5/result/arith_p5m_glm9_interfere'
SEED = 38681                    # identical to P5h main -> arm A bit-equal
N = 200
WINDOWS = (16, 20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
FLOOR_GATE = 0.8
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
# filler phrases: no colour/size/texture/material words; per-row selection
# makes arm C token-length identical to arm A
FILLERS = (
    'sits on the table',
    'sits on the old table',
    'was seen on the table',
    'was seen on the old table',
    'lies there on the table',
    'lies quietly on the table',
    'rests beside the old table',
    'was left there on the table',
    'was left there by the old gate',
)


def draw(n, seed=SEED):
    """Identical rng stream to P5H.gen_twoobj: nouns, colours, sizes, textures."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i1, i2 = rng.choice(len(NOUNS), 2, replace=False)
        n1, n2 = NOUNS[i1], NOUNS[i2]
        j1, j2, j3 = rng.choice(len(COLORS), 3, replace=False)
        c1, c2, c3 = COLORS[j1], COLORS[j2], COLORS[j3]
        k1, k2 = rng.choice(len(SIZES), 2, replace=False)
        s1, s2 = SIZES[k1], SIZES[k2]
        u1, u2 = rng.choice(len(TEXTURES), 2, replace=False)
        t1, t2 = TEXTURES[u1], TEXTURES[u2]
        out.append((n1, n2, c1, c2, c3, s1, s2, t1, t2))
    return out


def rows_a(n, seed=SEED):
    """Arm A: P5h replica. Uses P5H.gen_twoobj directly (bit-equal)."""
    return P5H.gen_twoobj(n, seed=seed)


def rows_b(n, seed=SEED):
    rows_o, rows_s, pairs = [], [], []
    for n1, n2, c1, c2, c3, s1, s2, t1, t2 in draw(n, seed):
        base = (f'The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c1} '
                f'{s2} {t2} object. Question: What color is the {n2}? Answer:')
        rows_o.append(dict(prompt=base, ci=c1))
        # s2 locates the n2 phrase (c1 occurs twice; replace the 2nd)
        tgt = f'is a {c1} {s2}'
        assert base.count(tgt) == 1
        rows_s.append(dict(prompt=base.replace(tgt, f'is a {c3} {s2}'), ci=c3))
        pairs.append(dict(i=len(rows_o) - 1, si=len(rows_s) - 1,
                          ci=c1, cj=c3))
    return rows_o, rows_s, pairs


def rows_c(n, tok, seed=SEED):
    rows_o, rows_s, pairs = [], [], []
    for n1, n2, c1, c2, c3, s1, s2, t1, t2 in draw(n, seed):
        # arm A prompt fixes the required token length
        pa = (f'The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c2} '
              f'{s2} {t2} object. Question: What color is the {n2}? Answer:')
        need = len(tok.encode(pa, add_special_tokens=False))
        cands = []
        for ph in FILLERS:
            pc = (f'The {n1} {ph}. The {n2} is a {c2} '
                  f'{s1} {t1} object. Question: What color is the {n2}? Answer:')
            lc = len(tok.encode(pc, add_special_tokens=False))
            if lc == need:
                cands.append(pc)
        assert cands, (pa, need)
        base = cands[0]
        rows_o.append(dict(prompt=base, ci=c2))
        tgt = f'is a {c2} {s1}'
        assert base.count(tgt) == 1
        rows_s.append(dict(prompt=base.replace(tgt, f'is a {c3} {s1}'), ci=c3))
        pairs.append(dict(i=len(rows_o) - 1, si=len(rows_s) - 1,
                          ci=c2, cj=c3))
    return rows_o, rows_s, pairs


def verdict_from(fa, fb, fc, maxa, maxb, maxc):
    if min(fa, fb, fc) < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if maxa >= WEAK_MIN:
        return 'REPLICATION-DRIFT'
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
            ('COMPETITION-KEY（E2）：去除颜色竞争（B 臂）恢复承载而 P5h 复刻（A 臂）'
             '失败——竞争性干扰是两对象承载失败的关键变量。'),
        'COMPETITION-PARTIAL':
            ('COMPETITION-PARTIAL（E2）：B/C 臂部分承载（0.1-0.5）——竞争是变量'
             '之一但不是全部，如实并列。'),
        'BINDING-KEY':
            ('BINDING-KEY（E2）：B 臂失败而 C 臂（无属性干扰物）恢复——两对象绑定'
             '结构本身是关键变量，竞争性干扰解释受挫。'),
        'ANOMALY-B-ONLY':
            ('ANOMALY-B-ONLY（E2）：仅 B 臂恢复（答案颜色需在上下文重复出现）——'
             '异常结果，如实报告不过度解读。'),
        'CARRY-ABSENT-GENERAL':
            ('CARRY-ABSENT-GENERAL（E2）：三臂全失败——质心差族在此模板族失效'
             '不是竞争混淆，方法/组织方式须另寻。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT（E2）：A 臂（P5h 精确复刻）flip≥0.1，P5h 失败'
             '未复现——判决不进理论账本，先查复现性。'),
        'MATERIAL-WEAK':
            ('MATERIAL-WEAK（E1）：地板低——材料无效，判决不进理论账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3874, prereg='COLOUR_P5M_GLM9_INTERFERE_PREREG_v1.md',
                arms=arms)


def scan_arm(model, rows_o, rows_s, pairs, model_tok, windows, name):
    print(f'== arm {name}: floor ==', flush=True)
    f = P5H.colour_floor(model, rows_o, model_tok)
    print(f'floor[{name}]: {f}', flush=True)
    print(f'== arm {name}: full_scan ==', flush=True)
    flip_prof, med_prof = P5H.full_scan(model, rows_o, rows_s, pairs,
                                        model_tok, windows)
    return dict(floor=f,
                flip={str(k): v for k, v in flip_prof.items()},
                med={str(k): v for k, v in med_prof.items()},
                max_flip=max(flip_prof.values()))


def selftest():
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            'models/hf/glm4-9b-chat-hf', local_files_only=True,
            trust_remote_code=True)
    except Exception as e:  # pragma: no cover
        print(f'tokenizer unavailable ({e}); skipping length asserts')
    # 1) arm A bit-equal to P5h material
    ra_o, ra_s, ra_p = rows_a(40)
    rb_o, rb_s, rb_p = P5H.gen_twoobj(40)
    assert [r['prompt'] for r in ra_o] == [r['prompt'] for r in rb_o]
    assert [r['ci'] for r in ra_o] == [r['ci'] for r in rb_o]
    assert [r['prompt'] for r in ra_s] == [r['prompt'] for r in rb_s]
    print('SELFTEST-1 arm A bit-equal P5h ok', flush=True)
    # 2) arm B invariants: answer colour occurs exactly twice, replacement ok
    ob, sb, pb = rows_b(40)
    for o, s, pd in zip(ob, sb, pb):
        assert o['prompt'].count(o['ci']) == 2
        assert s['prompt'].count(o['ci']) == 1 and s['ci'] == pd['cj']
        assert s['prompt'].count(pd['cj']) == 1
        assert s['prompt'] != o['prompt']
    print('SELFTEST-2 arm B ok', flush=True)
    # 3) arm C: length equality with arm A + replacement ok
    if tok is not None:
        oc, sc, pc = rows_c(40, tok)
        for (o1, o3, s3, pd) in zip(ra_o, oc, sc, pc):
            la = len(tok.encode(o1['prompt'], add_special_tokens=False))
            lc = len(tok.encode(o3['prompt'], add_special_tokens=False))
            assert la == lc, (la, lc)
            assert s3['prompt'] != o3['prompt']
            assert o3['prompt'].count(o3['ci']) == 1
            assert 'color' in o3['prompt'] and 'size' not in o3['prompt']
        print('SELFTEST-3 arm C length-match ok', flush=True)
    # 4) verdict tree
    assert verdict_from(1.0, 1.0, 1.0, 0.05, 0.6, 0.7) == 'COMPETITION-KEY'
    assert verdict_from(1.0, 1.0, 1.0, 0.05, 0.3, 0.6) == 'COMPETITION-PARTIAL'
    assert verdict_from(1.0, 1.0, 1.0, 0.05, 0.05, 0.6) == 'BINDING-KEY'
    assert verdict_from(1.0, 1.0, 1.0, 0.05, 0.6, 0.05) == 'ANOMALY-B-ONLY'
    assert verdict_from(1.0, 1.0, 1.0, 0.05, 0.05, 0.05) == \
        'CARRY-ABSENT-GENERAL'
    assert verdict_from(1.0, 1.0, 1.0, 0.2, 0.6, 0.7) == 'REPLICATION-DRIFT'
    assert verdict_from(0.5, 1.0, 1.0, 0.05, 0.6, 0.7) == 'MATERIAL-WEAK'
    assert isinstance(report('COMPETITION-KEY', {}, True), dict)
    print('SELFTEST-4 verdict tree ok', flush=True)
    print('P5M-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = 16 if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        tok = model.tok
        arms = {}
        ra_o, ra_s, ra_p = rows_a(n, seed=seed)
        arms['A_competition'] = scan_arm(model, ra_o, ra_s, ra_p, tok,
                                         windows, 'A')
        rb_o, rb_s, rb_p = rows_b(n, seed=seed)
        arms['B_repeated'] = scan_arm(model, rb_o, rb_s, rb_p, tok,
                                      windows, 'B')
        rc_o, rc_s, rc_p = rows_c(n, tok, seed=seed)
        arms['C_attrless'] = scan_arm(model, rc_o, rc_s, rc_p, tok,
                                      windows, 'C')
        vname = verdict_from(arms['A_competition']['floor'],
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
