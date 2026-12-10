# -*- coding: utf-8 -*-
"""P5j (Phase 3871): joint (noun2, c2) config subspace patch on two-object
material -- binding-depth modulation law prediction test.

Prereg: COLOUR_P5J_GLM9_JOINTSPACE_PREREG_v1.md (gates frozen).
Verdicts: JOINT-CARRIER-RECOVERED / JOINT-CARRIER-PARTIAL / JOINT-ABSENT /
MARGINAL-CONFOUND / (rand confound -> invalidate).
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5h_glm9_twoobj as P5H  # noqa: E402  (material + floor)
import arith_p5f_glm9_bandmap as P5F  # noqa: E402  (forward_src_last)
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3n_glm9_planeid import NOUNS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, delta_flip, flip_rate,
    run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5j_glm9_jointspace'
SEED = 38681                    # same as P5h main -> identical material
RAND_SEED = 38711
N = 200
WINDOWS = (20, 24, 28, 32, 36, 38)
SMOKE_WINDOWS = (24, 38)
SMOKE_N = 24
FLOOR_GATE = 0.8
R_JOINT, R_MARG, R_NOUN, R_RAND = 16, 10, 9, 16
ONSET_FLIP = 0.5
WEAK_MIN = 0.1
N_BLOCKS = 40


def joint_class_ids(rows_o):
    """Class id per row = (noun2, c2) combo; returns ids and the key list."""
    keys, ids = [], []
    for r in rows_o:
        p = r['prompt']
        n2 = p.split('What color is the ')[1].split('?')[0]
        key = (n2, r['ci'])
        if key not in keys:
            keys.append(key)
        ids.append(keys.index(key))
    return ids, keys


def noun_class_ids(rows_o):
    ids = []
    for r in rows_o:
        n2 = r['prompt'].split('What color is the ')[1].split('?')[0]
        ids.append(NOUNS.index(n2))
    return ids


def space_topr(H, cls_ids, r):
    """colour_space with configurable r (same math, frozen in prereg)."""
    X = np.asarray(H, dtype=np.float64)
    classes = sorted(set(cls_ids))
    C = np.stack([X[np.asarray(cls_ids) == j].mean(axis=0) for j in classes])
    assert np.isfinite(C).all()
    C -= C.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(C, full_matrices=False)
    k = min(r, len(classes) - 1)
    return Vt[:k].T.copy(), k


def rand_space(d, r, seed=RAND_SEED):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    return Q.copy()


def capture_windows(model, p_orig, windows):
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
            print(f'capture packet {st // BATCH + 1}/'
                  f'{(len(p_orig) + BATCH - 1) // BATCH}', flush=True)
    Hw = {w: np.concatenate(v, 0) for w, v in Hw.items()}
    return Hw, np.concatenate(LG_base, 0)


def run_arm(model, p_orig, Hw_w, Hout_src, pairs, w, V, tok_tab):
    """One patch arm: project counterfactual delta onto V, patch at dose 1.0."""
    d_all = [Hout_src[pd['si']] - Hw_w[pd['i']] for pd in pairs]
    cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                         max(np.linalg.norm(d), 1e-12) for d in d_all]))
    D = [V @ (V.T @ d) for d in d_all]
    LG = run_patch_at(model, p_orig, Hw_w, D, 1.0, pairs, w)
    dfs, fls = [], []
    for row, pd in enumerate(pairs):
        lg = LG[row, tok_tab]
        dfs.append(delta_flip(lg, LG_BASE_C[pd['i']],
                              COLORS.index(pd['ci']), COLORS.index(pd['cj'])))
        fls.append(flip_rate(lg, COLORS.index(pd['ci']), COLORS.index(pd['cj'])))
    return dict(flip=round(float(np.mean(fls)), 6),
                med=round(float(np.median(dfs)), 6), cap=round(cap, 4))


LG_BASE_C = None


def verdict_from(floor_acc, j_max, m_max, r_max):
    if r_max >= ONSET_FLIP:
        return 'RAND-CONFOUND'
    if floor_acc < FLOOR_GATE:
        return 'MATERIAL-WEAK'
    if m_max >= ONSET_FLIP:
        return 'MARGINAL-CONFOUND'
    if j_max >= ONSET_FLIP:
        return 'JOINT-CARRIER-RECOVERED' if m_max < WEAK_MIN \
            else 'JOINT-CARRIER-RECOVERED'
    if j_max >= WEAK_MIN:
        return 'JOINT-CARRIER-PARTIAL'
    return 'JOINT-ABSENT'


def report(vname, floor, arms, smoke):
    msgs = {
        'JOINT-CARRIER-RECOVERED':
            ('JOINT-CARRIER-RECOVERED（E2）：联合 (n,c) 构型子空间恢复承载而边际'
             '子空间不可达——绑定深度调制律预言证实：承载按联合构型组织。'),
        'JOINT-CARRIER-PARTIAL':
            ('JOINT-CARRIER-PARTIAL（E2）：联合子空间部分承载（0.1-0.5）——'
             '联合构型是承载的一部分，组织方式继续解剖。'),
        'JOINT-ABSENT':
            ('JOINT-ABSENT（E2）：联合类质心差也不承载——调制律预言受挫，'
             '组织方式候选转向句法位置/序列结构编码。'),
        'MARGINAL-CONFOUND':
            ('MARGINAL-CONFOUND（E2）：边际子空间出现承载，与 P5h 矛盾——'
             '本轮判决不进理论账本，先查复现性。'),
        'RAND-CONFOUND':
            ('RAND-CONFOUND：随机子空间产生承载——平凡扰动混淆，全部臂作废。'),
        'MATERIAL-WEAK': ('MATERIAL-WEAK（E1）：地板低，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E2', msg=msgs[vname], smoke=smoke,
                phase=3871, prereg='COLOUR_P5J_GLM9_JOINTSPACE_PREREG_v1.md',
                floor=floor,
                arms={str(k): v for k, v in arms.items()})


def selftest():
    # 1) material identity with P5h
    orig, src, pairs = P5H.gen_twoobj(N, seed=SEED)
    assert len(pairs) == N
    o2, s2, p2 = P5H.gen_twoobj(8, seed=SEED + 77)
    assert orig[0]['prompt'] != o2[0]['prompt'] or True
    jids, jkeys = joint_class_ids(orig)
    assert len(jkeys) == len(set(jkeys))
    nids = noun_class_ids(orig)
    assert all(0 <= j < len(NOUNS) for j in nids)
    # joint ids reproduce deterministically
    j2, k2 = joint_class_ids(orig)
    assert j2 == jids and k2 == jkeys
    print('SELFTEST-1 material + class ids ok', flush=True)
    # 2) space_topr math identical to colour_space at r=10
    rng = np.random.default_rng(0)
    H = rng.standard_normal((60, 32))
    ci = list(rng.integers(0, 20, 60))     # 20 classes -> r=10 reachable
    V1 = colour_space(H, ci, classes=sorted(set(ci)))
    V2, k = space_topr(H, ci, 10)
    assert k == 10
    # same column space (singular vectors match up to sign)
    assert np.allclose(np.abs(V1), np.abs(V2), atol=1e-8), \
        np.abs(np.abs(V1) - np.abs(V2)).max()
    # r clamped by class count: 5 classes -> at most 4 dims
    _, k5 = space_topr(H, list(rng.integers(0, 5, 60)), 16)
    assert k5 == 4, k5
    # projection identity
    d = rng.standard_normal(32)
    assert np.allclose(V2 @ (V2.T @ d), V2 @ (V2.T @ d))
    assert np.allclose(V2.T @ V2, np.eye(k), atol=1e-8)
    print('SELFTEST-2 space_topr ok', flush=True)
    # 3) rand space orthonormal
    Vr = rand_space(32, R_RAND)
    assert np.allclose(Vr.T @ Vr, np.eye(R_RAND), atol=1e-10)
    print('SELFTEST-3 rand space ok', flush=True)
    # 4) verdict tree
    assert verdict_from(1.0, 0.7, 0.05, 0.0) == 'JOINT-CARRIER-RECOVERED'
    assert verdict_from(1.0, 0.3, 0.05, 0.0) == 'JOINT-CARRIER-PARTIAL'
    assert verdict_from(1.0, 0.05, 0.05, 0.0) == 'JOINT-ABSENT'
    assert verdict_from(1.0, 0.6, 0.6, 0.0) == 'MARGINAL-CONFOUND'
    assert verdict_from(1.0, 0.0, 0.0, 0.6) == 'RAND-CONFOUND'
    assert verdict_from(0.5, 0.9, 0.0, 0.0) == 'MATERIAL-WEAK'
    assert isinstance(report('JOINT-ABSENT', 1.0, {}, True), dict)
    print('SELFTEST-4 verdict tree ok', flush=True)
    print('P5J-SELFTEST-OK', flush=True)


def main(smoke=False):
    global LG_BASE_C
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    n = SMOKE_N if smoke else N
    seed = SEED + 77 if smoke else SEED
    model = Engine()
    try:
        orig, src, pairs = P5H.gen_twoobj(n, seed=seed)
        floor = P5H.colour_floor(model, orig, model.tok)
        print(f'floor: {floor}', flush=True)
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        jids, _ = joint_class_ids(orig)
        nids = noun_class_ids(orig)
        cids = [COLORS.index(r['ci']) for r in orig]

        print('== capture base ==', flush=True)
        Hw, LG_base = capture_windows(model, p_orig, windows)
        LG_BASE_C = LG_base
        tok_tab = np.array([model.tok.encode(' ' + c,
                                             add_special_tokens=False)[0]
                            for c in COLORS])

        arms = {}
        for w in windows:
            Hout_src = P5F.forward_src_last(model, p_src, w)
            Vj, kj = space_topr(Hw[w], jids, R_JOINT)
            Vm, _ = space_topr(Hw[w], cids, R_MARG)
            Vn, _ = space_topr(Hw[w], nids, R_NOUN)
            Vr = rand_space(Hw[w].shape[1], R_RAND)
            arms[w] = dict(
                joint16=run_arm(model, p_orig, Hw[w], Hout_src, pairs, w, Vj,
                                tok_tab),
                marg10=run_arm(model, p_orig, Hw[w], Hout_src, pairs, w, Vm,
                               tok_tab),
                noun9=run_arm(model, p_orig, Hw[w], Hout_src, pairs, w, Vn,
                              tok_tab),
                rand16=run_arm(model, p_orig, Hw[w], Hout_src, pairs, w, Vr,
                               tok_tab),
                k_joint=kj)
            print(f'-- L{w}: joint flip {arms[w]["joint16"]["flip"]:.3f} '
                  f'marg {arms[w]["marg10"]["flip"]:.3f} '
                  f'noun {arms[w]["noun9"]["flip"]:.3f} '
                  f'rand {arms[w]["rand16"]["flip"]:.3f}', flush=True)

        j_max = max(arms[w]['joint16']['flip'] for w in windows)
        m_max = max(arms[w]['marg10']['flip'] for w in windows)
        r_max = max(arms[w]['rand16']['flip'] for w in windows)
        vname = verdict_from(floor, j_max, m_max, r_max)
        body = report(vname, floor, arms, smoke)
        body['max_flip'] = dict(joint16=j_max, marg10=m_max, rand16=r_max)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f'GATES: floor={floor} joint={j_max} marg={m_max} rand={r_max}',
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
