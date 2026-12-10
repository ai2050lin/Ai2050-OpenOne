# -*- coding: utf-8 -*-
"""P5s (Phase 3879): corrected-capture rerun of P5j joint-space and P5k
bind-control arms.

P5j/P5k verdicts are invalid-by-bug: their capture loop used
forward_blocks(b, b) (NO-OP -> token embeddings). This phase reruns both
protocols with the fixed capture (state AFTER block w, forward_blocks
per-block (b, b+1), P3m convention) plus the 3877 sanity gates.

Material A: P5H.gen_twoobj (ask n2) -- arms marg10/joint16/noun9/rand16.
Material B: P5K.gen_twoobj_n1 (ask n1) -- arms marg10/joint16.
WINDOWS = (24, 32, 36): pre-gate / gate-open / full-carry (runtime trim).

Prereg: COLOUR_P5S_GLM9_JOINT_RERUN_PREREG_v1.md (gates frozen).
Verdicts: JOINT-CARRIER-CONFIRMED / JOINT-NOUN-MIXED / JOINT-ABSENT-
CORROBORATED / JOINT-WEAK / NOUN-CARRIER / RAND-CONFOUND /
REPLICATION-FAIL / MATERIAL-WEAK / MACHINERY-FAIL.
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
import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (gen_twoobj + floor)
import arith_p5k_glm9_bindctrl as P5K  # noqa: E402  (gen_twoobj_n1)
import arith_p5j_glm9_jointspace as P5J  # noqa: E402  (space_topr, ids)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5s_glm9_joint_rerun'
SEED_A = 38681                   # P5j material identity
SEED_B = 38721                   # P5k material identity
N = 200
WINDOWS = (24, 32, 36)
SMOKE_WINDOWS = (32,)
SMOKE_N = 24
N_BLOCKS = 40
FLOOR_GATE = 0.8
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
R_JOINT, R_MARG, R_NOUN, R_RAND = 16, 10, 9, 16
RAND_SEED = 38791


def capture_fixed(model, p_orig, windows):
    """Fixed capture: state AFTER block w + 3877 sanity gates."""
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
            print(f'capture packet {st // BATCH + 1}/'
                  f'{(len(p_orig) + BATCH - 1) // BATCH}', flush=True)
    Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
    LGb = np.concatenate(LG_base, 0)
    for w in windows:
        sd = float(np.std(Hw[w], axis=0).max())
        nm = float(np.linalg.norm(Hw[w], axis=1).mean())
        assert sd > 0, f'rows identical at L{w} -> embedding capture bug'
        assert nm > 5.0, f'||Hw|| {nm} too small at L{w}'
        print(f'-- sanity L{w}: ||H|| {nm:.2f} row-std {sd:.4f}', flush=True)
    return Hw, LGb


def run_arm(model, p_orig, Hw_w, Hout_src, pairs, w, V, tok_tab, LGb):
    d_all = [Hout_src[pd['si']] - Hw_w[pd['i']] for pd in pairs]
    cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                         max(np.linalg.norm(d), 1e-12) for d in d_all]))
    D = [V @ (V.T @ d) for d in d_all]
    LG = run_patch_at(model, p_orig, Hw_w, D, 1.0, pairs, w)
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_tab]
        dfs.append(delta_flip(lg, LGb[pd['i']],
                              COLORS.index(pd['ci']), COLORS.index(pd['cj'])))
        fls.append(flip_rate(lg, COLORS.index(pd['ci']),
                             COLORS.index(pd['cj'])))
    return dict(flip=round(float(np.mean(fls)), 6),
                med=round(float(np.median(dfs)), 6), cap=round(cap, 4))


def rand_space(d, r, seed=RAND_SEED):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    return Q.copy()


def scan_material(model, tok, gen, n, windows, arms_wanted, tag):
    orig, src, pairs = gen(n)
    floor = P5H.colour_floor(model, orig, tok)
    print(f'floor[{tag}]: {floor}', flush=True)
    p_orig = [r['prompt'] for r in orig]
    p_src = [r['prompt'] for r in src]
    jids, _ = P5J.joint_class_ids(orig)
    nids = P5J.noun_class_ids(orig)
    cids = [COLORS.index(r['ci']) for r in orig]
    Hw, LGb = capture_fixed(model, p_orig, windows)
    tok_tab = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                        for c in COLORS])
    arms = {}
    for w in windows:
        Hout_src = P5F.forward_src_last(model, p_src, w)
        spaces = {
            'marg10': colour_space(Hw[w], cids, classes=sorted(set(cids))),
            'joint16': P5J.space_topr(Hw[w], jids, R_JOINT)[0],
            'noun9': P5J.space_topr(Hw[w], nids, R_NOUN)[0],
            'rand16': rand_space(Hw[w].shape[1], R_RAND),
        }
        arms[w] = {nm: run_arm(model, p_orig, Hw[w], Hout_src, pairs, w,
                               spaces[nm], tok_tab, LGb)
                   for nm in arms_wanted}
        print(f'-- [{tag}] L{w}: ' + ' '.join(
            f'{nm} flip {arms[w][nm]["flip"]:.3f} cap {arms[w][nm]["cap"]:.3f}'
            for nm in arms_wanted), flush=True)
    return dict(floor=floor, arms={str(k): v for k, v in arms.items()},
                maxs={nm: max(arms[w][nm]['flip'] for w in windows)
                      for nm in arms_wanted})


def verdict_a(floor, m_max, r_max, n_max, j_max):
    if floor < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if r_max >= ONSET_FLIP:
        return 'RAND-CONFOUND'
    if m_max < ONSET_FLIP:
        return 'REPLICATION-FAIL'
    if n_max >= ONSET_FLIP:
        return 'NOUN-CARRIER'
    if j_max >= ONSET_FLIP and n_max < WEAK_MIN:
        return 'JOINT-CARRIER-CONFIRMED'
    if j_max >= ONSET_FLIP:
        return 'JOINT-NOUN-MIXED'
    if j_max < WEAK_MIN:
        return 'JOINT-ABSENT-CORROBORATED'
    return 'JOINT-WEAK'


def report(vname, mat_a, mat_b, smoke):
    msgs = {
        'JOINT-CARRIER-CONFIRMED':
            ('JOINT-CARRIER-CONFIRMED（E2）：修正捕获后联合类（noun2×color）'
             '子空间承载而名词类不承载——P5j「联合不承载」翻案，承载确实按'
             '被问对象的联合结构组织。'),
        'JOINT-NOUN-MIXED':
            ('JOINT-NOUN-MIXED（E2）：联合类与名词类都承载——联合结构中的'
             '名词成分本身可承载，需解剖分离。'),
        'JOINT-ABSENT-CORROBORATED':
            ('JOINT-ABSENT-CORROBORATED（E2）：修正捕获后联合类仍不承载'
             '（颜色边际承载复现）——P5j「质心差族在两对象上只认颜色边际」'
             '升格为机器修正后的稳固事实。'),
        'JOINT-WEAK': ('JOINT-WEAK（E2）：联合类部分承载（0.1-0.5），'
                       '如实并列，需补窗细分。'),
        'NOUN-CARRIER': ('NOUN-CARRIER（E2）：名词类空间承载——异常，如实报告。'),
        'RAND-CONFOUND': ('RAND-CONFOUND：随机空间也承载，机器异常。'),
        'REPLICATION-FAIL': ('REPLICATION-FAIL：颜色边际未复现承载——'
                             '机器/材料异常，判决不进账本。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3879, prereg='COLOUR_P5S_GLM9_JOINT_RERUN_PREREG_v1.md',
                mat_a=mat_a, mat_b=mat_b)


def selftest():
    # 1) material identity (P5j seed)
    ra_o, _, _ = P5H.gen_twoobj(20, seed=SEED_A)
    rb_o, _, _ = P5H.gen_twoobj(20, seed=SEED_A)
    assert [r['prompt'] for r in ra_o] == [r['prompt'] for r in rb_o]
    print('SELFTEST-1 material A ok', flush=True)
    # 2) n1 generator: question noun = n1, counterfactual on c1
    rn_o, rn_s, rn_p = P5K.gen_twoobj_n1(20, seed=SEED_B)
    for r, pd in zip(rn_o, rn_p):
        q = r['prompt'].split('What color is the ')[1].split('?')[0]
        assert q == r['prompt'].split('The ')[1].split(' is a')[0]
        assert pd['ci'] in r['prompt'] and pd['ci'] != pd['cj']
    print('SELFTEST-2 n1 material ok', flush=True)
    # 3) space_topr: k = min(r, classes-1), orthonormal cols
    X = np.random.default_rng(1).standard_normal((30, 16))
    ids = [i % 6 for i in range(30)]
    V, k = P5J.space_topr(X, ids, 16)
    assert k == 5 and V.shape == (16, 5)
    assert np.allclose(V.T @ V, np.eye(5), atol=1e-8)
    print('SELFTEST-3 space_topr ok', flush=True)
    # 4) sanity gate math
    H = np.ones((10, 8))
    assert float(np.std(H, axis=0).max()) == 0.0
    print('SELFTEST-4 sanity gate ok', flush=True)
    # 5) verdict tree
    assert verdict_a(1.0, 0.9, 0.05, 0.05, 0.9) == 'JOINT-CARRIER-CONFIRMED'
    assert verdict_a(1.0, 0.9, 0.05, 0.6, 0.9) == 'NOUN-CARRIER'
    assert verdict_a(1.0, 0.9, 0.05, 0.05, 0.05) == \
        'JOINT-ABSENT-CORROBORATED'
    assert verdict_a(1.0, 0.9, 0.05, 0.05, 0.3) == 'JOINT-WEAK'
    assert verdict_a(1.0, 0.9, 0.6, 0.05, 0.9) == 'RAND-CONFOUND'
    assert verdict_a(1.0, 0.3, 0.05, 0.05, 0.9) == 'REPLICATION-FAIL'
    assert verdict_a(0.5, 0.9, 0.05, 0.05, 0.9) == 'MATERIAL-WEAK'
    assert isinstance(report('JOINT-WEAK', {}, {}, True), dict)
    print('P5S-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = SMOKE_N if smoke else N
    seed_b = SEED_B + 77 if smoke else SEED_B
    model = Engine()
    try:
        tok = model.tok
        mat_a = scan_material(model, tok, P5H.gen_twoobj, n, windows,
                              ('marg10', 'joint16', 'noun9', 'rand16'), 'A_n2')
        mat_b = scan_material(model, tok, P5K.gen_twoobj_n1, n, windows,
                              ('marg10', 'joint16'), 'B_n1')
        vname = verdict_a(mat_a['floor'], mat_a['maxs']['marg10'],
                          mat_a['maxs']['rand16'], mat_a['maxs']['noun9'],
                          mat_a['maxs']['joint16'])
        n1_max = mat_b['maxs']['marg10']
        n1_tag = ('N1-CARRIER' if n1_max >= ONSET_FLIP else
                  'N1-ABSENT' if n1_max < WEAK_MIN else 'N1-WEAK')
        body = report(vname, mat_a, mat_b, smoke)
        body['n1_tag'] = n1_tag
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname} | n1: {n1_tag}', flush=True)
        print('GATES: A maxs=%s B maxs=%s' % (mat_a['maxs'], mat_b['maxs']),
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
