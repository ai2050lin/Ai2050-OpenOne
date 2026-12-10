# -*- coding: utf-8 -*-
"""P6c (Phase 3907): is-a tree geometry showdown on expanded material.

P6b (3903) left the tree geometry underpowered (discrete null with 10
support points on 6 classes). This phase expands to 4 L2 groups x 4 L1
classes x 4 entities = 64 entities (1088 probes), cross-domain groups
(animals / vehicles / foods / furniture), with P6b's corrected statistics:
rank-truncated theta_min, shuffle nulls (N=20000), within-group contrast
planes (SVD top-3) pairwise principal angles with nulls, plane content,
and the scale-anchored L4 carrier arms (TRUE / WRONG / RAND).

Prereg: research/glm5/docs/P6C_ISA_EXPANDED_PREREG_v1.md
Verdicts: FLOOR-WEAK / MACHINERY-FAIL / READOUT-ABSENT /
{TREE-ROBUST,TREE-NULL}|{SHARED-PLANE,PLANES-DISTINCT}|
{EARLY-CARRIER-CONTENT,EARLY-SCALE-ONLY}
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
    BATCH, colour_space, forward_blocks, prepare)
from p6a_isa_first import capture, entity_mean, r_between  # noqa: E402
from p6b_isa_tree_quant import (  # noqa: E402
    min_principal_angle, cs_stats, null_dists, plane_basis,
    principal_angles, plane_null, eff_rank, top_tokens_for,
    parent_axis_and_within, build_dir_vectors, patch_multi, carrier_ok)

OUT = REPO / 'tests/gpt5/result/p6c_isa_expanded'
SEED = 39051
N_BLOCKS = 40
GROUPS = {
    '动物': {'鸟': ['麻雀', '鸽子', '老鹰', '天鹅'],
            '鱼': ['鲤鱼', '鲨鱼', '金鱼', '三文鱼'],
            '昆虫': ['蚂蚁', '蜜蜂', '蝴蝶', '蟑螂'],
            '哺乳动物': ['狗', '猫', '老虎', '大象']},
    '交通工具': {'汽车': ['轿车', '公交车', '卡车', '出租车'],
              '船': ['帆船', '轮船', '渔船', '军舰'],
              '飞机': ['客机', '战斗机', '直升机', '滑翔机'],
              '火车': ['高铁', '地铁', '动车', '货车']},
    '食物': {'水果': ['苹果', '橙子', '葡萄', '西瓜'],
            '蔬菜': ['白菜', '萝卜', '菠菜', '茄子'],
            '饮料': ['可乐', '牛奶', '果汁', '咖啡'],
            '主食': ['米饭', '面条', '馒头', '饺子']},
    '家具': {'桌子': ['餐桌', '书桌', '办公桌', '茶几'],
            '椅子': ['凳子', '扶手椅', '摇椅', '折叠椅'],
            '床': ['单人床', '双人床', '婴儿床', '上下铺'],
            '柜子': ['衣柜', '书柜', '鞋柜', '橱柜']},
}
FEWSHOT = ('香蕉是一种水果吗？答：是。\n沙发是一种家具吗？答：是。\n'
           '香蕉是一种家具吗？答：否。\n沙发是一种水果吗？答：否。\n')
CHECK_LAYERS = tuple(range(2, 40, 2))
PATCH_WINDOWS = (4,)
ANCHOR_SCALES = (1.0, 2.0, 4.0, 8.0)
SMOKE_ANCHOR_SCALES = (1.0, 4.0, 8.0)
N_PERM = 20000
N_PERM_SMOKE = 500
FLOOR_GATE = 0.85
R_L1_GATE = 0.05
THETA_MARGIN = 5.0
DIFF_MARGIN = 0.05
CARRIER_GATE = 0.30
CONTENT_MARGIN = 0.15
ONSET_GATE = 0.10
SMOKE_GROUPS_KEEP = 2   # smoke uses 2 groups
SMOKE_ENT_PER_CLASS = 1


def build_rows(smoke=False):
    l1_names, group_of_l1 = [], {}
    for gi, (g, cs) in enumerate(GROUPS.items()):
        for c in cs:
            l1_names.append(c)
            group_of_l1[c] = gi
    ents = []
    for g, cs in GROUPS.items():
        for c, es in cs.items():
            use = es[:SMOKE_ENT_PER_CLASS] if smoke else es
            for e in use:
                ents.append((e, l1_names.index(c)))
    rows = []
    for e, li in ents:
        cls = l1_names[li]
        own_g = group_of_l1[cls]
        gname = list(GROUPS)[own_g]
        probes = [(cls, 'TRUE_L1'), (gname, 'TRUE_L2')]
        probes += [(c, 'FALSE_SIB') for c in GROUPS[gname] if c != cls]
        probes += [(c, 'FALSE_CROSS') for c in l1_names
                   if group_of_l1[c] != own_g]
        for cat, ptype in probes:
            rows.append(dict(entity=e, cat=cat, ptype=ptype, l1=li,
                             grp=own_g,
                             prompt=f'{FEWSHOT}{e}是一种{cat}吗？答：'))
    if smoke:
        keep_g = {0, 1}
        keep_e = {e for e, li in ents
                  if group_of_l1[l1_names[li]] in keep_g}
        rows = [r for r in rows if r['entity'] in keep_e]
    return rows, ents, l1_names, group_of_l1


def spans_of(model, rows):
    out = []
    for r in rows:
        tok = model.tok
        p1 = tok.encode(FEWSHOT, add_special_tokens=False)
        p2 = tok.encode(FEWSHOT + r['entity'], add_special_tokens=False)
        p3 = tok.encode(r['prompt'], add_special_tokens=False)
        assert p3[:len(p2)] == p2 and p2[:len(p1)] == p1, r['entity']
        out.append(list(range(len(p1), len(p2))))
    return out


def cat_spans_of(model, rows):
    out = []
    for r in rows:
        p = r['prompt']
        enc = model.tok(p, add_special_tokens=False,
                        return_offsets_mapping=True)
        offs = enc['offset_mapping']
        e_end = len(FEWSHOT) + len(r['entity'])
        a = p.index(r['cat'], e_end)
        b = a + len(r['cat'])
        span = [i for i, (x, y) in enumerate(offs) if x < b and y > a]
        assert all(offs[i][0] >= a and offs[i][1] <= b for i in span), r
        out.append(span)
    return out


def answer_tokens(model):
    a = model.tok.encode('是', add_special_tokens=False)
    b = model.tok.encode('否', add_special_tokens=False)
    assert len(a) == 1 and len(b) == 1, (a, b)
    return int(a[0]), int(b[0])


def null_dists_g(C0, g_labels, n_perm, rng):
    """4-group mirror of p6b null_dists (parent_axis_and_within_g)."""
    thetas, diffs = [], []
    gl = np.asarray(g_labels)
    for _ in range(n_perm):
        p = rng.permutation(gl)
        u, Sw, _ = parent_axis_and_within_g(C0, p)
        thetas.append(min_principal_angle(Sw, u))
        diffs.append(cs_stats(C0, p)[2])
    return np.asarray(thetas), np.asarray(diffs)


def parent_axis_and_within_g(C0, g_labels):
    """G-group generalization of p6b's parent_axis_and_within: u = top
    principal axis of the between-group centroid scatter (cents are
    relative to the grand mean because C0 is centered). For 2 groups the
    scatter is rank-1 along the centroid-contrast direction, so this
    reduces exactly to the p6b definition (up to sign, which
    min_principal_angle is invariant to). Sw: stacked within-group
    contrast rows."""
    g_labels = np.asarray(g_labels)
    groups = sorted(set(g_labels.tolist()))
    cents = np.stack([C0[g_labels == g].mean(0) for g in groups])
    # top eigenvector of the (rank<=G) between-group scatter Sb = C^T C
    # == top right singular vector of cents (16 x d SVD, milliseconds;
    # eigh on the 4096 x 4096 Sb costs ~21 s/perm and is infeasible for
    # 20000 permutations)
    _, _, Vt = np.linalg.svd(cents, full_matrices=False)
    u = Vt[0] / max(float(np.linalg.norm(Vt[0])), 1e-12)
    Sw = []
    for g in groups:
        cells = C0[g_labels == g]
        gm = cells.mean(0)
        Sw += [c - gm for c in cells]
    return u, np.stack(Sw), groups


def third_class_4g(rows, i, l1_names, group_of, allowed=None):
    """Mismatch third class for the 4-group structure: cross-group, not
    the probed class, optionally restricted to present classes."""
    r = rows[i]
    cross = [c for c in l1_names if group_of[c] != r['grp']]
    if allowed is not None:
        cross = [c for c in cross if c in allowed]
    cand = [c for c in cross if c != r['cat']]
    assert cand, (r, cross)
    return cand[i % len(cand)]


def build_dir_vectors_4g(Hs_cat, rows, w, tl_rows, present, tgt_idx,
                         l1_names, group_of):
    name_of = {l1_names[j]: j for j in present}
    Xc = np.stack([Hs_cat[w][i].mean(0) for i in tl_rows])
    V = colour_space(Xc, [rows[i]['l1'] for i in tl_rows], classes=present)
    cat_mean = {}
    for j in present:
        sel = [i for i in tl_rows if rows[i]['l1'] == j]
        cat_mean[j] = np.stack(
            [Hs_cat[w][i].mean(0) for i in sel]).mean(0)
    D_true, D_wrong = [], []
    for i in tgt_idx:
        h = Hs_cat[w][i].mean(0)
        D_true.append(V @ (V.T @ (cat_mean[rows[i]['l1']] - h)))
        cp = third_class_4g(rows, i, l1_names, group_of,
                            allowed={l1_names[j] for j in present})
        D_wrong.append(V @ (V.T @ (cat_mean[name_of[cp]] - h)))
    return V, cat_mean, np.stack(D_true), np.stack(D_wrong)


def verdict_from(floor_min, r_l1, tree, plane, early_car):
    if floor_min < FLOOR_GATE:
        return 'FLOOR-WEAK'
    if r_l1 < R_L1_GATE:
        return 'READOUT-ABSENT'
    return '|'.join(['TREE-ROBUST' if tree else 'TREE-NULL',
                     'SHARED-PLANE' if plane else 'PLANES-DISTINCT',
                     'EARLY-' + ('CARRIER-CONTENT' if early_car
                                 else 'SCALE-ONLY')])


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n_perm = N_PERM_SMOKE if smoke else N_PERM
    scales = SMOKE_ANCHOR_SCALES if smoke else ANCHOR_SCALES
    rng = np.random.default_rng(SEED)
    rows, ents, l1_names, group_of_l1 = build_rows(smoke)
    model = Engine()
    try:
        spans = spans_of(model, rows)
        cat_spans = cat_spans_of(model, rows)
        yi, ni = answer_tokens(model)
        prompts = [r['prompt'] for r in rows]

        print(f'== capture n={len(rows)} ==', flush=True)
        Hs_span, Hs_cat, Hs_ans, LG, widths, width = capture(
            model, prompts, spans, cat_spans, CHECK_LAYERS)

        sanity = {}
        for L in CHECK_LAYERS:
            H = np.concatenate([Hs_span[L][i] for i in range(len(rows))], 0)
            std = float(H.std(axis=0).mean())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{L}'] = dict(std=round(std, 4), norm=round(nn, 2))
            floor_n = 0.2 if L < 16 else 5.0
            assert std > 0 and nn > floor_n, (L, std, nn)

        two = LG[:, [yi, ni]]
        yes = two.argmax(-1) == 0
        cells = {}
        for pt in ('TRUE_L1', 'TRUE_L2', 'FALSE_SIB', 'FALSE_CROSS'):
            idx = [i for i, r in enumerate(rows) if r['ptype'] == pt]
            want = pt.startswith('TRUE')
            cells[pt] = round(float(np.mean(yes[idx] == want)), 4)
        floor_min = min(cells.values())
        floor = dict(cells=cells, min=round(floor_min, 4))
        print(f'floor: {floor}', flush=True)
        if floor_min < FLOOR_GATE:
            body = dict(verdict='FLOOR-WEAK', phase=3907, smoke=smoke,
                        floor=floor, sanity=sanity)
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: FLOOR-WEAK', flush=True)
            return body

        l1_labels = [r['l1'] for r in rows]
        r_raw, r_scan = {}, {}
        for L in CHECK_LAYERS:
            em = entity_mean(Hs_span[L], spans)
            v = r_between(em, l1_labels, sorted(set(l1_labels)))
            r_raw[L] = v
            r_scan[str(L)] = round(v, 4)
        lstar = max(CHECK_LAYERS, key=lambda L: (r_raw[L], L))
        r_l1 = r_raw[lstar]
        print(f'r_L1: l*={lstar} r={r_l1:.4f}', flush=True)
        if r_l1 < R_L1_GATE:
            body = dict(verdict='READOUT-ABSENT', phase=3907, smoke=smoke,
                        floor=floor, sanity=sanity, r_scan=r_scan)
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: READOUT-ABSENT', flush=True)
            return body

        # ---- geometry with fine-grained nulls ----
        print('== geometry ==', flush=True)
        em = entity_mean(Hs_span[lstar], spans)
        present = sorted(set(l1_labels))
        C = np.stack([em[np.asarray(l1_labels) == j].mean(0)
                      for j in present])
        C0 = C - C.mean(0, keepdims=True)
        g_of_l1 = np.asarray([group_of_l1[l1_names[j]] for j in present])
        u, Sw, groups = parent_axis_and_within_g(C0, g_of_l1)
        theta_obs = min_principal_angle(Sw, u)
        w_obs, c_obs, diff_obs = cs_stats(C0, g_of_l1)
        theta_null, diff_null = null_dists_g(C0, g_of_l1, n_perm, rng)
        theta_n95 = float(np.percentile(theta_null, 95))
        diff_n95 = float(np.percentile(diff_null, 95))
        p_theta = float((theta_null >= theta_obs - 1e-9).mean())
        p_diff = float((diff_null >= diff_obs - 1e-9).mean())
        tree_ok = (theta_obs >= theta_n95 + THETA_MARGIN
                   and diff_obs > diff_n95 + DIFF_MARGIN)
        print(f'theta={theta_obs:.2f} null95={theta_n95:.2f} '
              f'p={p_theta:.5f} diff={diff_obs:.4f} null95={diff_n95:.4f} '
              f'p={p_diff:.5f}', flush=True)

        planes, spectra = {}, {}
        for g in groups:
            cells_g = C0[g_of_l1 == g]
            gm = cells_g.mean(0)
            Swg = np.stack([c - gm for c in cells_g])
            B, S = plane_basis(Swg, 3)
            planes[g] = B
            spectra[g] = [round(float(x), 3) for x in S]
        pang_pairs, pang_null = {}, {}
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ga, gb = groups[a], groups[b]
                ang = principal_angles(planes[ga], planes[gb])
                pang_pairs[f'{ga}-{gb}'] = [round(float(x), 1)
                                            for x in ang[:3]]
        pang_null = plane_null(C0, g_of_l1, n_perm, rng, 3)
        pang_n5 = float(np.percentile(pang_null, 5))
        min_pang = min(min(v) for v in pang_pairs.values())
        plane_ok = min_pang <= pang_n5
        print(f'plane pairs {pang_pairs} null5={pang_n5:.1f} '
              f'min={min_pang:.1f}', flush=True)

        eff = {g: round(eff_rank(spectra[g]), 2) for g in groups}
        u_proj = top_tokens_for(model, u.reshape(-1, 1))
        plane_proj = {g: top_tokens_for(model, planes[g]) for g in groups}

        geom = dict(lstar=lstar, r_l1=round(r_l1, 4), r_scan=r_scan,
                    theta_min=round(theta_obs, 2),
                    theta_null95=round(theta_n95, 2), p_theta=p_theta,
                    within_cs=round(w_obs, 4), cross_cs=round(c_obs, 4),
                    diff=round(diff_obs, 4), diff_null95=round(diff_n95, 4),
                    p_diff=p_diff, tree_ok=bool(tree_ok),
                    spectra=spectra, eff_rank=eff,
                    plane_pairs=pang_pairs, plane_null5=round(pang_n5, 2),
                    plane_ok=bool(plane_ok), parent_axis_tokens=u_proj,
                    plane_tokens=plane_proj)

        # ---- E2: L4 anchored carrier arms ----
        print('== patch ==', flush=True)
        tgt_idx = [i for i, r in enumerate(rows)
                   if r['ptype'] == 'FALSE_SIB']
        tl_rows = [i for i, r in enumerate(rows)
                   if r['ptype'] == 'TRUE_L1']
        w = PATCH_WINDOWS[0]
        V, cm, Dt, Dw = build_dir_vectors_4g(Hs_cat, rows, w, tl_rows,
                                             present, tgt_idx, l1_names,
                                             group_of_l1)
        nrm = np.linalg.norm(Dt, axis=1, keepdims=True)
        rand_by_s = {}
        for s in scales:
            R = []
            for i in range(len(tgt_idx)):
                v = rng.standard_normal(Dt.shape[1])
                v = v / max(float(np.linalg.norm(v)), 1e-12)
                R.append(v[None, :] * (s * nrm[i]))
            fl = patch_multi(model, prompts, widths, width, cat_spans,
                             tgt_idx, {w: np.stack(R)}, ni, yi)
            rand_by_s[s] = round(float(np.mean(fl)), 4)
            print(f'-- L{w} rand s={s}: flip {rand_by_s[s]:.4f}',
                  flush=True)
        s_star = next((s for s in scales if rand_by_s[s] >= ONSET_GATE),
                      max(scales))
        Rs = []
        for i in range(len(tgt_idx)):
            v = rng.standard_normal(Dt.shape[1])
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            Rs.append(v[None, :] * (s_star * nrm[i]))
        arms = {}
        for name, Dm in (('true', Dt), ('wrong', Dw),
                         ('rand', np.stack(Rs))):
            fl = patch_multi(model, prompts, widths, width, cat_spans,
                             tgt_idx, {w: Dm}, ni, yi)
            arms[name] = round(float(np.mean(fl)), 4)
            print(f'-- L{w} {name}: flip {arms[name]:.4f}', flush=True)
        early_car = carrier_ok(arms['true'], arms['wrong'], arms['rand'])

        vname = verdict_from(floor_min, r_l1, tree_ok, plane_ok, early_car)
        body = dict(verdict=vname, phase=3907, smoke=smoke,
                    prereg='P6C_ISA_EXPANDED_PREREG_v1.md',
                    floor=floor, sanity=sanity, geometry=geom,
                    patch=dict(window=w, rand_scan=rand_by_s, s_star=s_star,
                               arms=arms),
                    gates=dict(floor=FLOOR_GATE, theta=THETA_MARGIN,
                               diff=DIFF_MARGIN, carrier=CARRIER_GATE,
                               content=CONTENT_MARGIN, onset=ONSET_GATE))
        (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        if not smoke:
            dump = {f'ans_L{L}': Hs_ans[L] for L in CHECK_LAYERS}
            dump.update(em=em, C0=C0, g_of_l1=g_of_l1,
                        Dtrue_L4=Dt, Dwrong_L4=Dw)
            np.savez_compressed(OUT / 'native_states.npz', **dump)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    rng = np.random.default_rng(0)
    rows, ents, l1_names, group_of = build_rows()
    n_cls = sum(len(cs) for cs in GROUPS.values())
    assert len(ents) == 64 and n_cls == 16, (len(ents), n_cls)
    assert len(rows) == 64 * 17, len(rows)
    from collections import Counter
    cnt = Counter(r['ptype'] for r in rows)
    assert cnt == {'TRUE_L1': 64, 'TRUE_L2': 64, 'FALSE_SIB': 192,
                   'FALSE_CROSS': 768}, cnt
    assert all(r['prompt'].startswith('香蕉是一种水果吗') for r in rows)
    assert not ({r['entity'] for r in rows} & {'香蕉', '沙发'})
    # null support: 16 classes into 4 labeled groups of 4 -> huge support
    import math
    support = math.factorial(16) // (math.factorial(4) ** 4)
    assert support > 1000000, support
    # verdict tree
    v = verdict_from(0.95, 0.3, True, False, True)
    assert v == 'TREE-ROBUST|PLANES-DISTINCT|EARLY-CARRIER-CONTENT', v
    assert verdict_from(0.8, 0.3, True, False, True) == 'FLOOR-WEAK'
    assert verdict_from(0.95, 0.01, True, False, True) == 'READOUT-ABSENT'
    assert verdict_from(0.95, 0.3, False, False, False) == \
        'TREE-NULL|PLANES-DISTINCT|EARLY-SCALE-ONLY'
    # smoke material: groups 0-1 rows only (8 entities x 17 probes);
    # ents_s keeps 1 entity per class across all 16 classes
    rows_s, ents_s, _, _ = build_rows(True)
    assert len(ents_s) == 16 and len(rows_s) == 8 * 17, \
        (len(ents_s), len(rows_s))
    # third_class_4g works for the 4-group structure
    sib = [i for i, r in enumerate(rows) if r['ptype'] == 'FALSE_SIB']
    for i in sib[:20]:
        cp = third_class_4g(rows, i, l1_names, group_of)
        assert group_of[cp] != rows[i]['grp'] and cp != rows[i]['cat']
    # parent_axis_and_within_g: 4-group synthetic -> within contrasts
    # orthogonal to parent axis; 2-group case equals p6b contrast direction
    import sys as _sys
    _sys.path.insert(0, 'tests/gpt5')
    from p6b_isa_tree_quant import (parent_axis_and_within,
                                    min_principal_angle)
    Q = np.linalg.qr(rng.standard_normal((64, 8)))[0]
    e0, e1, e2, e3 = (Q[:, i] for i in range(4))
    rows4 = [10 * e0 + v for v in (-e1, np.zeros(64), e1)] + \
            [-10 * e0 + v for v in (-e2, np.zeros(64), e2)] + \
            [10 * e0 + 6 * e3 + v for v in (-e1, np.zeros(64), e1)] + \
            [-10 * e0 + 6 * e3 + v for v in (-e2, np.zeros(64), e2)]
    C4 = np.stack(rows4)
    C4 = C4 - C4.mean(0, keepdims=True)
    gl4 = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    u4, Sw4, gs4 = parent_axis_and_within_g(C4, gl4)
    assert gs4 == [0, 1, 2, 3] and Sw4.shape == (12, 64)
    assert abs(min_principal_angle(Sw4, u4) - 90.0) < 1e-4
    # 2-group equivalence
    C2, gl2 = C4[:6], gl4[:6]
    C2 = C2 - C2.mean(0, keepdims=True)
    u2a, Sw2a, _ = parent_axis_and_within_g(C2, gl2)
    u2b, Sw2b, _ = parent_axis_and_within(C2, gl2)
    assert abs(abs(u2a @ u2b) - 1.0) < 1e-10
    assert np.allclose(Sw2a, Sw2b)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
