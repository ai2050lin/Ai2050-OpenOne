# -*- coding: utf-8 -*-
"""P6a (Phase 3900): knowledge-network first battle -- is-a chain floor,
category readout kinetics, additive-vs-nested composition geometry,
first-cut carrier patch at entity span.

Prereg: P6A_ISA_FIRST_PREREG_v1.md (G5 amended v2 pre-freeze: nested-factor
principal-angle test replaces non-identifiable two-way ANOVA).
Verdicts: FLOOR-WEAK / READOUT-ABSENT / CARRIER-ADDITIVE / CARRIER-NESTED /
GEOMETRY-ADDITIVE-NOCARRIER / GEOMETRY-NESTED-NOCARRIER / MACHINERY-FAIL.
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

OUT = REPO / 'tests/gpt5/result/p6a_isa_first'
SEED = 39001
N_BLOCKS = 40
GROUPS = {
    '食物': {'水果': ['苹果', '葡萄', '西瓜'],
           '蔬菜': ['白菜', '萝卜', '菠菜'],
           '饮料': ['可乐', '牛奶', '果汁']},
    '交通工具': {'汽车': ['轿车', '公交车', '卡车'],
              '船': ['帆船', '轮船', '渔船'],
              '飞机': ['客机', '战斗机', '直升机']},
}
ABS_CATS = ['乐器', '玩具']
FEWSHOT = ('香蕉是一种水果吗？答：是。\n沙发是一种家具吗？答：是。\n'
           '香蕉是一种家具吗？答：否。\n沙发是一种水果吗？答：否。\n')
CHECK_LAYERS = tuple(range(2, 40, 2))          # post-block capture layers
WINDOWS = (4, 8, 12, 16, 20, 24, 28, 32, 36)   # patch windows (even, subset)
SMOKE_WINDOWS = (4, 36)
FLOOR_GATE = 0.85
R_L1_GATE = 0.05
FLIP_GATE = 0.10
RAND_MARGIN = 0.02
THETA_ADDITIVE = 60.0     # deg; >= -> ADDITIVE


def build_rows(smoke=False):
    """Rows: 9 probes per entity. Span positions shared per entity."""
    l1_names = []
    for cats in GROUPS.values():
        l1_names += list(cats.keys())
    group_of_l1 = {}
    for gi, (g, cs) in enumerate(GROUPS.items()):
        for c in cs:
            group_of_l1[c] = gi
    ents = []
    for g, cs in GROUPS.items():
        for c, es in cs.items():
            for e in es:
                ents.append((e, l1_names.index(c)))
    rows = []
    for e, li in ents:
        own_g = next(g for g, cs in GROUPS.items() if l1_names[li] in cs)
        sibs = [c for c in GROUPS[own_g].keys() if c != l1_names[li]]
        cross = [c for c in l1_names if c not in GROUPS[own_g]]
        probes = [(l1_names[li], 'TRUE_L1')]
        probes += [(own_g, 'TRUE_L2')]
        probes += [(c, 'FALSE_SIB') for c in sibs]
        probes += [(c, 'FALSE_CROSS') for c in cross]
        probes += [(c, 'FALSE_ABS') for c in ABS_CATS]
        for cat, ptype in probes:
            rows.append(dict(entity=e, cat=cat, ptype=ptype, l1=li,
                             grp=group_of_l1[l1_names[li]]))
    if smoke:
        keep = {0, 7, 13}
        sel = {ents[k][0] for k in keep}
        rows = [r for r in rows if r['entity'] in sel]
    for r in rows:
        r['prompt'] = f'{FEWSHOT}{r["entity"]}是一种{r["cat"]}吗？答：'
    return rows, ents, l1_names


def spans_of(model, rows):
    """Incremental-encoding spans; (ids_full, span_idx) per row."""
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
    """Token span of the category word in each probe (offset mapping)."""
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
        assert sum(offs[i][1] - offs[i][0] for i in span) == b - a, r
        out.append(span)
    return out


def answer_tokens(model):
    a = model.tok.encode('是', add_special_tokens=False)
    b = model.tok.encode('否', add_special_tokens=False)
    assert len(a) == 1 and len(b) == 1, (a, b)
    return int(a[0]), int(b[0])


def capture(model, prompts, spans, cat_spans, layers):
    """Forward all; capture post-block states at entity span, category span
    and answer pos. Returns Hs_span {L: list (k_i,d)}, Hs_cat {L: list},
    Hs_ans {L: (n,d)}, LG (n, V), widths, width."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    Hs_span = {L: [] for L in layers}
    Hs_cat = {L: [] for L in layers}
    Hs_ans = {L: [] for L in layers}
    LG = []
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in layers:
                    hs, hc, ha = [], [], []
                    for row, gi in enumerate(chunk):
                        w0 = width - widths[gi]
                        sp = [w0 + i for i in spans[gi]]
                        cs = [w0 + i for i in cat_spans[gi]]
                        hs.append(xb[row, sp].float().cpu().numpy())
                        hc.append(xb[row, cs].float().cpu().numpy())
                        ha.append(xb[row, w0 + widths[gi] - 1].float()
                                  .cpu().numpy())
                    Hs_span[b].append(hs)          # ragged
                    Hs_cat[b].append(hc)           # ragged
                    Hs_ans[b].append(np.stack(ha))
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'capture packet {st // BATCH + 1}/'
                  f'{(n + BATCH - 1) // BATCH}', flush=True)
    Hs_span = {L: [a for batch in v for a in batch] for L, v in Hs_span.items()}
    Hs_cat = {L: [a for batch in v for a in batch] for L, v in Hs_cat.items()}
    Hs_ans = {L: np.concatenate(v, 0) for L, v in Hs_ans.items()}
    return Hs_span, Hs_cat, Hs_ans, np.concatenate(LG, 0), widths, width


def entity_mean(Hs_span, spans):
    """(n, d) mean over span tokens (Hs_span: list of (k_i, d))."""
    out = []
    for i, H in enumerate(Hs_span):
        assert H.shape[0] == len(spans[i]), (i, H.shape)
        out.append(H.mean(0))
    return np.stack(out)


def r_between(H, labels, classes):
    X = np.asarray(H, dtype=np.float64)
    X = X - X.mean(0, keepdims=True)
    tot = float((X ** 2).sum())
    if tot <= 0:
        return 0.0
    bet = 0.0
    for j in classes:
        sel = np.asarray(labels) == j
        k = int(sel.sum())
        if k == 0:
            continue
        m = X[sel].mean(0)
        bet += float(k * (m ** 2).sum())
    return bet / tot


def min_principal_angle(Sw, u):
    """theta_min between span(Sw rows) (<=4d) and single axis u."""
    _, _, Vt = np.linalg.svd(np.asarray(Sw, dtype=np.float64),
                             full_matrices=False)
    B = Vt.T                      # (d, k) orthonormal basis of row space
    p = float(np.linalg.norm(B.T @ u))
    return float(np.degrees(np.arccos(min(1.0, max(0.0, p)))))


def verdict_from(floor_min, r_l1, theta_min, max_flip, flip_star, flip_rand):
    if floor_min < FLOOR_GATE:
        return 'FLOOR-WEAK'
    if r_l1 < R_L1_GATE:
        return 'READOUT-ABSENT'
    carrier = (max_flip >= FLIP_GATE and flip_star > flip_rand + RAND_MARGIN)
    if theta_min >= THETA_ADDITIVE:
        return 'CARRIER-ADDITIVE' if carrier \
            else 'GEOMETRY-ADDITIVE-NOCARRIER'
    return 'CARRIER-NESTED' if carrier else 'GEOMETRY-NESTED-NOCARRIER'


def report(vname, floor, sanity, kin, geom, patch, smoke):
    msgs = {
        'CARRIER-ADDITIVE':
            ('CARRIER-ADDITIVE（E2）：is-a 类别几何可分（L1 对比子空间）、'
             '真类方向 patch 可转移承载，且组内偏离与父轴近正交——'
             '平权类集加性几何足以表达 is-a，旧数学在此粒度够用；'
             '预言 A（嵌套）在该层位否定。'),
        'CARRIER-NESTED':
            ('CARRIER-NESTED（E2）：承载成立且组内偏离与父轴主角度小——'
             '层次嵌套几何（子类方向含父轴分量），线性子空间平移族'
             '表达不完整，新数学候选成立。'),
        'GEOMETRY-ADDITIVE-NOCARRIER':
            ('GEOMETRY-ADDITIVE-NOCARRIER（E1）：类别几何可分且加性，'
             '但 patch 无承载——P5v 悖论扩展到知识域：关系信息'
             '不在类均值几何的可读出承载通道，需关系方向新算法。'),
        'GEOMETRY-NESTED-NOCARRIER':
            ('GEOMETRY-NESTED-NOCARRIER（E1）：几何嵌套但不可承载——'
             '知识网络的层次结构存在于不可 patch 的几何中，'
             '载体在别处（生成步分解候选，预言 B）。'),
        'READOUT-ABSENT':
            ('READOUT-ABSENT（E1）：实体位几何中 L1 类别可分性低于门——'
             '类别信息不在实体位残差流（可能在别处/别形式）。'),
        'FLOOR-WEAK': ('FLOOR-WEAK：地板 <0.85——判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname],
                smoke=smoke, phase=3900, prereg='P6A_ISA_FIRST_PREREG_v1.md',
                floor=floor, capture=sanity, kinetics=kin,
                geometry=geom, patch=patch)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    rows, ents, l1_names = build_rows(smoke)
    spans = None
    model = Engine()
    try:
        spans = spans_of(model, rows)
        cat_spans = cat_spans_of(model, rows)
        yi, ni = answer_tokens(model)
        prompts = [r['prompt'] for r in rows]

        print('== capture ==', flush=True)
        Hs_span, Hs_cat, Hs_ans, LG, widths, width = capture(
            model, prompts, spans, cat_spans, CHECK_LAYERS)

        # G1 sanity (scale-aware: early blocks live at embedding scale ~1;
        # the norm>5 gate applies to mid/late layers, cf. hard-facts ‖H‖~40)
        sanity = {}
        for L in CHECK_LAYERS:
            H = np.concatenate([Hs_span[L][i] for i in range(len(rows))], 0)
            std = float(H.std(axis=0).mean())
            nn = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'L{L}'] = dict(std=round(std, 4), norm=round(nn, 2))
            floor_n = 0.2 if L < 16 else 5.0
            assert std > 0 and nn > floor_n, (L, std, nn)

        # G2 floor: restricted argmax over {是,否}; col0=是 -> yes iff argmax==0
        two = LG[:, [yi, ni]]
        yes = two.argmax(-1) == 0
        cells = {}
        for pt in ('TRUE_L1', 'TRUE_L2', 'FALSE_SIB', 'FALSE_CROSS',
                   'FALSE_ABS'):
            idx = [i for i, r in enumerate(rows) if r['ptype'] == pt]
            want = pt.startswith('TRUE')
            cells[pt] = round(float(np.mean(yes[idx] == want)), 4)
        floor_min = min(cells.values())
        floor = dict(cells=cells, min=round(floor_min, 4),
                     acc=round(float(np.mean([
                         yes[i] == rows[i]['ptype'].startswith('TRUE')
                         for i in range(len(rows))])), 4))
        print(f'floor: {floor}', flush=True)
        if floor_min < FLOOR_GATE:
            body = report('FLOOR-WEAK', floor, sanity, {}, {}, {}, smoke)
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: FLOOR-WEAK', flush=True)
            return body

        # kinetics: margin lg(是)-lg(否) per layer per ptype
        kin = {}
        for L in CHECK_LAYERS:
            ha = Hs_ans[L]
            norm_mod = model.decoder.norm
            p = next(norm_mod.parameters())
            import torch
            xb_t = torch.from_numpy(np.ascontiguousarray(ha)).to(
                p.device, dtype=p.dtype)
            with model.t.no_grad():
                lg = model.model.lm_head(norm_mod(xb_t))
            lg = lg.detach().cpu().float().numpy()
            m = lg[:, yi] - lg[:, ni]
            kin[str(L)] = {pt: round(float(np.median(
                m[[i for i, r in enumerate(rows)
                   if r['ptype'] == pt]])), 3)
                for pt in ('TRUE_L1', 'TRUE_L2', 'FALSE_SIB')}

        # G3: r_L1 scan at entity mean
        l1_labels = [r['l1'] for r in rows]
        r_scan = {}
        for L in CHECK_LAYERS:
            em = entity_mean(Hs_span[L], spans)
            r_scan[str(L)] = round(r_between(em, l1_labels,
                                             sorted(set(l1_labels))), 4)
        lstar = max(windows, key=lambda L: r_scan[str(L)])   # patch-eligible
        r_l1 = r_scan[str(lstar)]
        print(f'r_L1 scan: {r_scan} -> l*={lstar} r={r_l1}', flush=True)
        if r_l1 < R_L1_GATE:
            body = report('READOUT-ABSENT', floor, sanity, kin,
                          dict(r_scan=r_scan, lstar=lstar, r_l1=r_l1),
                          {}, smoke)
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: READOUT-ABSENT', flush=True)
            return body

        # G5 geometry at l*
        em = entity_mean(Hs_span[lstar], spans)
        present = sorted(set(l1_labels))
        C = np.stack([em[np.asarray(l1_labels) == j].mean(0)
                      for j in present])
        C0 = C - C.mean(0, keepdims=True)
        g_of_l1 = []
        for j in present:
            name = l1_names[j]
            g_of_l1.append(next(i for i, (g, cs) in enumerate(GROUPS.items())
                                if name in cs))
        g_of_l1 = np.asarray(g_of_l1)
        groups_present = sorted(set(g_of_l1.tolist()))
        assert len(groups_present) == 2, 'both L2 groups required'
        d_L2 = (C0[g_of_l1 == groups_present[0]].mean(0)
                - C0[g_of_l1 == groups_present[1]].mean(0))
        u = d_L2 / max(np.linalg.norm(d_L2), 1e-12)
        Sw = []
        for g in groups_present:
            cells_g = C0[g_of_l1 == g]
            gm = cells_g.mean(0)
            Sw += [c - gm for c in cells_g]
        Sw = np.stack(Sw)
        theta_min = min_principal_angle(Sw, u)
        sib_cos = []
        sib_vecs = {groups_present[0]: [], groups_present[1]: []}
        for g in groups_present:
            cells_g = C0[g_of_l1 == g]
            for a in range(len(cells_g)):
                for b in range(a + 1, len(cells_g)):
                    v = cells_g[a] - cells_g[b]
                    v = v / max(np.linalg.norm(v), 1e-12)
                    sib_cos.append(abs(float(v @ u)))
                    sib_vecs[g].append(v)
        within_cs, cross_cs = [], []
        gA, gB = groups_present
        for a in sib_vecs[gA]:
            for b in sib_vecs[gA]:
                if a is not b:
                    within_cs.append(abs(float(a @ b)))
        for a in sib_vecs[gB]:
            for b in sib_vecs[gB]:
                if a is not b:
                    within_cs.append(abs(float(a @ b)))
        for a in sib_vecs[gA]:
            for b in sib_vecs[gB]:
                cross_cs.append(abs(float(a @ b)))
        # monotonicity: entity closer to own group centroid than other's
        grp_labels = [r['grp'] for r in rows]
        mu = {g: em[np.asarray(grp_labels) == g].mean(0)
              for g in range(len(GROUPS))}
        mono_rate = float(np.mean([
            (np.linalg.norm(em[i] - mu[grp_labels[i]]) <
             np.linalg.norm(em[i] - mu[1 - grp_labels[i]]))
            for i in range(len(rows))]))
        r_l2 = r_between(em, grp_labels, range(len(GROUPS)))
        geom = dict(r_scan=r_scan, lstar=lstar, r_l1=r_l1, r_l2=r_l2,
                    theta_min=round(theta_min, 2),
                    sib_abs_cos_mean=round(float(np.mean(sib_cos)), 4),
                    within_cs=round(float(np.mean(within_cs))
                                    if within_cs else 0.0, 4),
                    cross_cs=round(float(np.mean(cross_cs))
                                   if cross_cs else 0.0, 4),
                    mono_rate=round(mono_rate, 4))
        print(f'geometry: theta_min={theta_min:.1f} r_L2={r_l2:.4f} '
              f'mono={mono_rate:.3f}', flush=True)

        # E2 patch (v2): FALSE_SIB rows, patch the CATEGORY span with the
        # true-vs-wrong class-mean contrast direction projected on V.
        # v1 lesson: entity-span patch is a structural no-op -- entity-span
        # states depend only on the shared prefix (causality), so
        # h_src - h_tgt = 0 there. The class information lives at the cat
        # token, which differs between source (TRUE_L1) and target rows.
        tgt_idx = [i for i, r in enumerate(rows) if r['ptype'] == 'FALSE_SIB']
        tl_rows = [i for i, r in enumerate(rows) if r['ptype'] == 'TRUE_L1']
        present = sorted(set(l1_labels))
        prof = {}
        rng = np.random.default_rng(SEED)
        flip_star = flip_rand = None
        for w in windows:
            # per-class mean of cat-span states from TRUE_L1 rows
            cat_mean = {}
            for j in present:
                sel = [i for i in tl_rows if rows[i]['l1'] == j]
                cat_mean[j] = np.stack(
                    [Hs_cat[w][i].mean(0) for i in sel]).mean(0)
            Xc = np.stack([Hs_cat[w][i].mean(0) for i in tl_rows])
            V = colour_space(Xc, [rows[i]['l1'] for i in tl_rows],
                             classes=present)
            D = []
            for i in tgt_idx:
                # move the row's cat-token state toward its true-class mean
                dv = cat_mean[rows[i]['l1']] - Hs_cat[w][i].mean(0)
                D.append(V @ (V.T @ dv))
            fls = patch_span(model, prompts, widths, width, cat_spans,
                             tgt_idx, D, w, ni, yi)
            prof[str(w)] = dict(flip=round(float(np.mean(fls)), 4),
                                flip_rand=None)
            if w == lstar:
                # random-direction control, same per-row norms
                Dr = []
                for i in range(len(tgt_idx)):
                    nrm = np.linalg.norm(D[i], axis=-1, keepdims=True)
                    Dr.append(rng.standard_normal(D[i].shape) * nrm)
                flr = patch_span(model, prompts, widths, width, cat_spans,
                                 tgt_idx, Dr, w, ni, yi)
                flip_rand = float(np.mean(flr))
                prof[str(w)]['flip_rand'] = round(flip_rand, 4)
            print(f'-- L{w}: flip {prof[str(w)]["flip"]:.3f}'
                  + (f' rand {flip_rand:.3f}' if flip_rand is not None
                     and w == lstar else ''), flush=True)
        max_flip = max(p['flip'] for p in prof.values())
        flip_star = prof[str(lstar)]['flip']
        patch = dict(profile={k: v for k, v in prof.items()},
                     max_flip=max_flip, flip_star=flip_star,
                     flip_rand=flip_rand, lstar=lstar, n_tgt=len(tgt_idx))
        vname = verdict_from(floor_min, r_l1, theta_min, max_flip,
                             flip_star, flip_rand if flip_rand is not None
                             else 0.0)
        body = report(vname, floor, sanity, kin, geom, patch, smoke)
        (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: floor=%.3f r_l1=%.3f theta=%.1f flip*=%.3f '
              'maxflip=%.3f rand=%.3f' % (
                  floor_min, r_l1, theta_min, flip_star, max_flip,
                  flip_rand if flip_rand is not None else -1), flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def patch_span(model, prompts, widths, width, spans, tgt_idx, D, w, ni, yi):
    """Forward 0..w on targets, patch span states, forward rest -> flip."""
    t = model.t
    fls = []
    with t.no_grad():
        for st in range(0, len(tgt_idx), BATCH):
            chunk = tgt_idx[st:st + BATCH]
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk])
            xb = forward_blocks(model, xb, ang, mask, 0, w + 1)
            for row, gi in enumerate(chunk):
                w0 = width - widths[gi]
                sp = [w0 + i for i in spans[gi]]
                dv = t.tensor(np.asarray(D[st + row], dtype=np.float32),
                              dtype=xb.dtype, device='cuda')
                xb[row, sp] = xb[row, sp] + dv
            xb = forward_blocks(model, xb, ang, mask, w + 1, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            two = lg[:, -1].detach().cpu().float().numpy()[:, [yi, ni]]
            # col0=是 -> flip to 是 iff argmax==0
            fls += [int(np.argmax(two[k]) == 0) for k in range(len(chunk))]
            print(f'patch[L{w}] packet {st // BATCH + 1}/'
                  f'{(len(tgt_idx) + BATCH - 1) // BATCH}', flush=True)
    return fls


def selftest():
    # 1) verdict tree
    assert verdict_from(0.5, 0.2, 80, 0.3, 0.3, 0.0) == 'FLOOR-WEAK'
    assert verdict_from(0.9, 0.01, 80, 0.3, 0.3, 0.0) == 'READOUT-ABSENT'
    assert verdict_from(0.9, 0.2, 75, 0.30, 0.3, 0.01) == 'CARRIER-ADDITIVE'
    assert verdict_from(0.9, 0.2, 75, 0.05, 0.05, 0.01) == \
        'GEOMETRY-ADDITIVE-NOCARRIER'
    assert verdict_from(0.9, 0.2, 40, 0.30, 0.3, 0.01) == 'CARRIER-NESTED'
    assert verdict_from(0.9, 0.2, 40, 0.05, 0.05, 0.01) == \
        'GEOMETRY-NESTED-NOCARRIER'
    # carrier blocked when random control matches
    assert verdict_from(0.9, 0.2, 75, 0.30, 0.30, 0.29) == \
        'GEOMETRY-ADDITIVE-NOCARRIER'
    # 2) principal angle: orthogonal factors -> 90
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((64, 8)))[0]
    u = Q[:, 0]
    Sw = np.stack([Q[:, 1], Q[:, 2], Q[:, 3], Q[:, 4]])
    assert abs(min_principal_angle(Sw, u) - 90.0) < 1e-6
    # aligned -> 0
    Sw2 = np.stack([u, Q[:, 2], Q[:, 3], Q[:, 4]])
    assert min_principal_angle(Sw2, u) < 0.01
    # 45 deg
    Sw3 = np.stack([(u + Q[:, 1]) / np.sqrt(2), Q[:, 2], Q[:, 3], Q[:, 4]])
    assert abs(min_principal_angle(Sw3, u) - 45.0) < 1e-6
    # 3) r_between: perfect class separation -> 1
    X = np.concatenate([np.full((8, 8), v) for v in (0.0, 0.0, 0.0,
                                                     10.0, 10.0, 10.0)])
    lab = [0] * 24 + [1] * 24
    assert r_between(X, lab, range(2)) > 0.999
    # no separation
    X2 = rng.standard_normal((48, 8))
    assert r_between(X2, lab, range(2)) < 0.2
    # 4) build_rows: probe counts and no overlap with demo entities
    rows, ents, l1_names = build_rows()
    assert len(rows) == 162 and len(ents) == 18
    from collections import Counter
    cnt = Counter(r['ptype'] for r in rows)
    assert cnt == {'TRUE_L1': 18, 'TRUE_L2': 18, 'FALSE_SIB': 36,
                   'FALSE_CROSS': 54, 'FALSE_ABS': 36}, cnt
    assert not ({r['entity'] for r in rows} &
                {'香蕉', '沙发'}), 'demo overlap'
    # all probes use known-format prompts
    assert all(r['prompt'].startswith('香蕉是一种水果吗') for r in rows)
    assert isinstance(report('CARRIER-NESTED', {}, {}, {}, {}, {}, True),
                      dict)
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
