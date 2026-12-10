# -*- coding: utf-8 -*-
"""P6b (Phase 3903): is-a tree geometry quantification + scale-anchored
dual-segment patch on GLM-9B.

E1 geometry: shuffle-null for theta_min and within-vs-cross |cos| contrast;
within-group contrast planes (SVD top-2), plane-plane principal angles with
permutation null; plane content via unembedding projection.
E2 carrier/repair: per-window scale anchoring via random-direction onset;
arms TRUE / WRONG-third-class-centroid / RANDOM at anchored scale at early
(L4,L8) and late (L32,L36,L38) windows; repair map via L4 + re-injection
combos (natural-scale re-patch at w2 in {8,12,16,20}, anchored re-patch at
L36).

Prereg: research/glm5/docs/P6B_ISA_TREE_QUANT_PREREG_v1.md
Verdict parts: TREE-ROBUST|TREE-NULL, SHARED-PLANE|PLANES-DISTINCT,
EARLY-{CARRIER-CONTENT,SCALE-ONLY}, LATE-{...}, REPAIR-{REWRITABLE,LOCKED}-LATE
plus FLOOR-WEAK / MACHINERY-FAIL (not entered into ledger).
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
from p6a_isa_first import (  # noqa: E402
    GROUPS, N_BLOCKS, build_rows, spans_of, cat_spans_of, answer_tokens,
    capture, entity_mean, r_between)

OUT = REPO / 'tests/gpt5/result/p6b_isa_tree_quant'
SEED = 39031
CHECK_LAYERS = tuple(range(2, 40, 2))
EARLY = (4, 8)
LATE = (32, 36, 38)
PATCH_WINDOWS = EARLY + LATE
REINJECT = (8, 12, 16, 20)
ANCHOR_SCALES = (1.0, 2.0, 4.0, 8.0, 16.0)
SMOKE_ANCHOR_SCALES = (1.0, 4.0, 16.0)
ONSET_GATE = 0.10
CARRIER_GATE = 0.30
CONTENT_MARGIN = 0.15
THETA_MARGIN = 5.0
DIFF_MARGIN = 0.05
REPAIR_GATE = 0.50
N_PERM = 2000
N_PERM_SMOKE = 200
FLOOR_GATE = 0.85
R_L1_GATE = 0.05
TOPK_TOKENS = 8


def parent_axis_and_within(C0, g_labels):
    """Parent axis u from group-centroid contrast; stacked within-group
    contrast rows Sw. C0 (n_cls, d) centered; g_labels (n_cls,)."""
    groups = sorted(set(np.asarray(g_labels).tolist()))
    assert len(groups) == 2, groups
    d = (C0[np.asarray(g_labels) == groups[0]].mean(0)
         - C0[np.asarray(g_labels) == groups[1]].mean(0))
    u = d / max(float(np.linalg.norm(d)), 1e-12)
    Sw = []
    for g in groups:
        cells = C0[np.asarray(g_labels) == g]
        gm = cells.mean(0)
        Sw += [c - gm for c in cells]
    return u, np.stack(Sw), groups


def min_principal_angle(Sw, u, tol=1e-8):
    """theta_min between span(Sw rows) and single axis u.

    Rank-truncated: only right singular vectors with singular value above
    tol*max(S) enter the projection norm. p6a's untruncated version
    contaminated theta with arbitrary null-space completion directions
    whenever Sw had zero/low-rank rows (its 6-row Sw has rank <= 4), so
    P6a's theta_min=83.2deg is a lower bound; this is the corrected
    statistic."""
    _, S, Vt = np.linalg.svd(np.asarray(Sw, dtype=np.float64),
                             full_matrices=False)
    if len(S) == 0 or S.max() <= 0:
        return 90.0
    keep = S > S.max() * tol
    if not keep.any():
        return 90.0
    p = float(np.linalg.norm(Vt[keep] @ np.asarray(u, dtype=np.float64)))
    return float(np.degrees(np.arccos(min(1.0, max(0.0, p)))))


def sib_vectors(C0, g_labels):
    """Normalized sibling contrast vectors per group."""
    groups = sorted(set(np.asarray(g_labels).tolist()))
    sib = {g: [] for g in groups}
    for g in groups:
        cells = C0[np.asarray(g_labels) == g]
        for a in range(len(cells)):
            for b in range(a + 1, len(cells)):
                v = cells[a] - cells[b]
                v = v / max(float(np.linalg.norm(v)), 1e-12)
                sib[g].append(v)
    return sib, groups


def cs_stats(C0, g_labels):
    sib, groups = sib_vectors(C0, g_labels)
    within = []
    for g in groups:
        vs = sib[g]
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                within.append(abs(float(vs[a] @ vs[b])))
    cross = [abs(float(sib[groups[0]][a] @ sib[groups[1]][b]))
             for a in range(len(sib[groups[0]]))
             for b in range(len(sib[groups[1]]))]
    w = float(np.mean(within)) if within else 0.0
    c = float(np.mean(cross)) if cross else 0.0
    return w, c, w - c


def null_dists(C0, g_labels, n_perm, rng):
    """Shuffle class->group assignment; recompute theta_min and cs-diff."""
    thetas, diffs = [], []
    gl = np.asarray(g_labels)
    for _ in range(n_perm):
        p = rng.permutation(gl)
        u, Sw, _ = parent_axis_and_within(C0, p)
        thetas.append(min_principal_angle(Sw, u))
        diffs.append(cs_stats(C0, p)[2])
    return np.asarray(thetas), np.asarray(diffs)


def plane_basis(Sw_g, k=2):
    """Orthonormal basis (d, k) of within-group contrast rows + spectrum."""
    _, S, Vt = np.linalg.svd(np.asarray(Sw_g, dtype=np.float64),
                             full_matrices=False)
    return Vt.T[:, :k], S


def principal_angles(A, B):
    """Principal angles (deg, ascending) between orthonormal bases A, B."""
    s = np.linalg.svd(np.asarray(A).T @ np.asarray(B),
                      compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return np.degrees(np.arccos(s))


def plane_null(C0, g_labels, n_perm, rng, k=2):
    """Null for cross-group plane min principal angle under class->group
    label shuffle."""
    gl = np.asarray(g_labels)
    vals = []
    for _ in range(n_perm):
        p = rng.permutation(gl)
        bases = []
        for g in sorted(set(p.tolist())):
            cells = C0[p == g]
            gm = cells.mean(0)
            Swg = np.stack([c - gm for c in cells])
            B, _ = plane_basis(Swg, k)
            bases.append(B)
        if min(b.shape[1] for b in bases) < 1:
            continue
        vals.append(float(principal_angles(bases[0], bases[1]).min()))
    return np.asarray(vals)


def eff_rank(S):
    """Participation-ratio effective rank of a singular spectrum."""
    S = np.asarray(S, dtype=np.float64)
    S = S[S > 1e-12]
    if len(S) == 0:
        return 0.0
    return float((S.sum() ** 2) / (S ** 2).sum())


def top_tokens_for(model, basis_rows, topk=TOPK_TOKENS):
    """Top |projection| vocab tokens for each basis row (d, k) basis."""
    import torch
    W = model.model.lm_head.weight
    bt = torch.from_numpy(np.asarray(basis_rows, dtype=np.float32)).to(
        W.device, dtype=W.dtype)
    with model.t.no_grad():
        proj = (W @ bt).float().cpu().numpy()   # (V, k)
    out = []
    for j in range(proj.shape[1]):
        idx = np.argsort(-np.abs(proj[:, j]))[:topk]
        out.append([(model.tok.decode([int(i)]),
                     round(float(proj[i, j]), 3)) for i in idx])
    return out


def third_class(rows, i, l1_names, allowed=None):
    """Deterministic mismatch third class for FALSE_SIB row i: cross-group,
    not the probed class; optionally restricted to classes present in the
    material (smoke subsets)."""
    r = rows[i]
    own_g = r['grp']
    probed = r['cat']
    cross = [c for c in l1_names
             if next(gi for gi, (g, cs) in enumerate(GROUPS.items())
                     if c in cs) != own_g]
    if allowed is not None:
        cross = [c for c in cross if c in allowed]
    cand = [c for c in cross if c != probed]
    assert cand, (r, cross)
    return cand[i % len(cand)]


def patch_multi(model, prompts, widths, width, cat_spans, tgt_idx, inj,
                ni, yi):
    """Multi-window span injection. inj: {w: (n_tgt, d) addend broadcast to
    the cat span}. Returns per-row flip to 是."""
    t = model.t
    wins = sorted(inj)
    fls = []
    with t.no_grad():
        for st in range(0, len(tgt_idx), BATCH):
            chunk = tgt_idx[st:st + BATCH]
            xb, ang, mask = prepare(model, [prompts[i] for i in chunk])
            prev = 0
            for w in wins:
                xb = forward_blocks(model, xb, ang, mask, prev, w + 1)
                prev = w + 1
                for row, gi in enumerate(chunk):
                    w0 = width - widths[gi]
                    sp = [w0 + i for i in cat_spans[gi]]
                    dv = t.tensor(np.asarray(inj[w][st + row],
                                             dtype=np.float32),
                                  dtype=xb.dtype, device='cuda')
                    xb[row, sp] = xb[row, sp] + dv
            xb = forward_blocks(model, xb, ang, mask, prev, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            two = lg[:, -1].detach().cpu().float().numpy()[:, [yi, ni]]
            fls += [int(np.argmax(two[k]) == 0) for k in range(len(chunk))]
            print(f'patch wins={wins} packet {st // BATCH + 1}/'
                  f'{(len(tgt_idx) + BATCH - 1) // BATCH}', flush=True)
    return fls


def carrier_ok(f_true, f_wrong, f_rand):
    return (f_true >= CARRIER_GATE
            and f_true - f_wrong >= CONTENT_MARGIN
            and f_true - f_rand >= CONTENT_MARGIN)


def compose_verdict(tree, plane, early_car, late_car, repair):
    v = ['TREE-ROBUST' if tree else 'TREE-NULL',
         'SHARED-PLANE' if plane else 'PLANES-DISTINCT',
         'EARLY-' + ('CARRIER-CONTENT' if early_car else 'SCALE-ONLY'),
         'LATE-' + ('CARRIER-CONTENT' if late_car else 'SCALE-ONLY'),
         repair]
    return '|'.join(v)


def build_dir_vectors(Hs_cat, rows, w, tl_rows, present, tgt_idx, l1_names):
    """Per-window V, class means and per-target D_true / D_wrong."""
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
        cp = third_class(rows, i, l1_names,
                         allowed={l1_names[j] for j in present})
        D_wrong.append(V @ (V.T @ (cat_mean[name_of[cp]] - h)))
    return V, cat_mean, np.stack(D_true), np.stack(D_wrong)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n_perm = N_PERM_SMOKE if smoke else N_PERM
    scales = SMOKE_ANCHOR_SCALES if smoke else ANCHOR_SCALES
    reinj = (8,) if smoke else REINJECT
    rows, ents, l1_names = build_rows(False)
    if smoke:
        # need >=2 classes per L2 group for within-group geometry to exist
        keep = {'苹果', '白菜', '轿车', '帆船'}
        rows = [r for r in rows if r['entity'] in keep]
    model = Engine()
    try:
        spans = spans_of(model, rows)
        cat_spans = cat_spans_of(model, rows)
        yi, ni = answer_tokens(model)
        prompts = [r['prompt'] for r in rows]

        print('== capture ==', flush=True)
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
        floor_acc = float(np.mean([
            yes[i] == rows[i]['ptype'].startswith('TRUE')
            for i in range(len(rows))]))
        floor = dict(acc=round(floor_acc, 4))
        print(f'floor acc: {floor_acc:.4f}', flush=True)
        if floor_acc < FLOOR_GATE:
            body = dict(verdict='FLOOR-WEAK', phase=3903, smoke=smoke,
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
        # unrounded values; ties broken toward the later layer
        lstar = max(CHECK_LAYERS, key=lambda L: (r_raw[L], L))
        r_l1 = r_scan[str(lstar)]
        print(f'r_L1 scan: {r_scan} -> l*={lstar} r={r_l1}', flush=True)
        if r_l1 < R_L1_GATE:
            body = dict(verdict='READOUT-ABSENT', phase=3903, smoke=smoke,
                        floor=floor, sanity=sanity, r_scan=r_scan)
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: READOUT-ABSENT', flush=True)
            return body

        # ---- E1 geometry with permutation nulls ----
        print('== geometry ==', flush=True)
        em = entity_mean(Hs_span[lstar], spans)
        present = sorted(set(l1_labels))
        C = np.stack([em[np.asarray(l1_labels) == j].mean(0)
                      for j in present])
        C0 = C - C.mean(0, keepdims=True)
        g_of_l1 = []
        for j in present:
            name = l1_names[j]
            g_of_l1.append(next(gi for gi, (g, cs) in enumerate(GROUPS.items())
                                if name in cs))
        g_of_l1 = np.asarray(g_of_l1)
        rng = np.random.default_rng(SEED)

        u, Sw, groups = parent_axis_and_within(C0, g_of_l1)
        theta_obs = min_principal_angle(Sw, u)
        w_obs, c_obs, diff_obs = cs_stats(C0, g_of_l1)
        theta_null, diff_null = null_dists(C0, g_of_l1, n_perm, rng)
        theta_n95 = float(np.percentile(theta_null, 95))
        diff_n95 = float(np.percentile(diff_null, 95))
        tree_ok = (theta_obs >= theta_n95 + THETA_MARGIN
                   and diff_obs > diff_n95 + DIFF_MARGIN)
        print(f'theta={theta_obs:.1f} null95={theta_n95:.1f} '
              f'diff={diff_obs:.3f} null95={diff_n95:.3f}', flush=True)

        bases, spectra = {}, {}
        for g in groups:
            cells = C0[g_of_l1 == g]
            gm = cells.mean(0)
            Swg = np.stack([c - gm for c in cells])
            B, S = plane_basis(Swg, 2)
            bases[g] = B
            spectra[g] = [round(float(x), 3) for x in S]
        pang_obs = principal_angles(bases[groups[0]], bases[groups[1]])
        pang_null = plane_null(C0, g_of_l1, n_perm, rng, 2)
        pang_n5 = float(np.percentile(pang_null, 5))
        plane_ok = float(pang_obs.min()) <= pang_n5
        print(f'plane angles={np.round(pang_obs, 1).tolist()} '
              f'null5={pang_n5:.1f}', flush=True)

        eff = {g: round(eff_rank(spectra[g]), 2) for g in groups}
        u_proj = top_tokens_for(model, u.reshape(-1, 1))
        plane_proj = {g: top_tokens_for(model, bases[g]) for g in groups}

        geom = dict(
            lstar=lstar, r_l1=r_l1, r_scan=r_scan,
            theta_min=round(theta_obs, 2), theta_null95=round(theta_n95, 2),
            within_cs=round(w_obs, 4), cross_cs=round(c_obs, 4),
            diff=round(diff_obs, 4), diff_null95=round(diff_n95, 4),
            tree_ok=bool(tree_ok),
            spectra=spectra, eff_rank=eff,
            plane_angles=[round(float(x), 1) for x in pang_obs],
            plane_null5=round(pang_n5, 2), plane_ok=bool(plane_ok),
            parent_axis_tokens=u_proj,
            plane_tokens=plane_proj)
        print(f'eff_rank={eff} tree_ok={tree_ok} plane_ok={plane_ok}',
              flush=True)

        # ---- E2 patch: scale-anchored arms + repair map ----
        print('== patch ==', flush=True)
        tgt_idx = [i for i, r in enumerate(rows) if r['ptype'] == 'FALSE_SIB']
        tl_rows = [i for i, r in enumerate(rows) if r['ptype'] == 'TRUE_L1']
        Dv = {}
        for w in PATCH_WINDOWS:
            V, cm, Dt, Dw = build_dir_vectors(Hs_cat, rows, w, tl_rows,
                                              present, tgt_idx, l1_names)
            Dv[w] = dict(D_true=Dt, D_wrong=Dw)

        prof = {}
        anchor = {}
        for w in PATCH_WINDOWS:
            Dt = Dv[w]['D_true']
            nrm = np.linalg.norm(Dt, axis=1, keepdims=True)
            rand_by_s = {}
            for s in scales:
                R = []
                for i in range(len(tgt_idx)):
                    v = rng.standard_normal(Dt.shape[1])
                    v = v / max(float(np.linalg.norm(v)), 1e-12)
                    R.append(v[None, :] * (s * nrm[i]))
                inj = {w: np.stack(R)}
                fl = patch_multi(model, prompts, widths, width, cat_spans,
                                 tgt_idx, inj, ni, yi)
                rand_by_s[s] = round(float(np.mean(fl)), 4)
            s_star = None
            for s in scales:
                if rand_by_s[s] >= ONSET_GATE:
                    s_star = s
                    break
            anchored = s_star is not None
            if not anchored:
                s_star = max(scales)
            Rs = []
            for i in range(len(tgt_idx)):
                v = rng.standard_normal(Dt.shape[1])
                v = v / max(float(np.linalg.norm(v)), 1e-12)
                Rs.append(v[None, :] * (s_star * nrm[i]))
            arms = {}
            for name, Dm in (('true', Dt), ('wrong', Dv[w]['D_wrong']),
                             ('rand', np.stack(Rs))):
                fl = patch_multi(model, prompts, widths, width, cat_spans,
                                 tgt_idx, {w: Dm * (1.0 if name != 'rand'
                                                    else 1.0)}, ni, yi)
                arms[name] = round(float(np.mean(fl)), 4)
            prof[str(w)] = dict(rand_scan=rand_by_s, s_star=s_star,
                                anchored=anchored, **arms)
            anchor[w] = s_star
            print(f'L{w}: rand_scan={rand_by_s} s*={s_star} arms={arms}',
                  flush=True)

        early_car = carrier_ok(prof['4']['true'], prof['4']['wrong'],
                               prof['4']['rand'])
        late_car = any(carrier_ok(prof[str(w)]['true'], prof[str(w)]['wrong'],
                                  prof[str(w)]['rand']) for w in LATE)

        # repair map (natural-scale D_true)
        fl_l4 = patch_multi(model, prompts, widths, width, cat_spans,
                            tgt_idx, {4: Dv[4]['D_true']}, ni, yi)
        fl_l4 = round(float(np.mean(fl_l4)), 4)
        repair_map = {'L4_only': fl_l4}
        for w2 in reinj:
            Dt2 = Dv[w2]['D_true'] if w2 in Dv else None
            if Dt2 is None:
                V, cm, Dt2, Dw2 = build_dir_vectors(
                    Hs_cat, rows, w2, tl_rows, present, tgt_idx, l1_names)
            fl = patch_multi(model, prompts, widths, width, cat_spans,
                             tgt_idx, {4: Dv[4]['D_true'], w2: Dt2}, ni, yi)
            repair_map[f'L4+L{w2}'] = round(float(np.mean(fl)), 4)
        # late re-injection at anchored scale: per-row rescale to
        # s36 * ||D_true|| (direction preserved)
        s36 = anchor[36]
        nrm36 = np.linalg.norm(Dv[36]['D_true'], axis=1, keepdims=True)
        Dt36s = (Dv[36]['D_true']
                 / np.maximum(nrm36, 1e-12) * (s36 * nrm36))
        fl = patch_multi(model, prompts, widths, width, cat_spans,
                         tgt_idx, {4: Dv[4]['D_true'], 36: Dt36s}, ni, yi)
        comb_late = round(float(np.mean(fl)), 4)
        repair_map['L4+L36_anchored'] = comb_late
        print(f'repair map: {repair_map}', flush=True)
        repair = ('REPAIR-REWRITABLE-LATE' if comb_late >= REPAIR_GATE
                  else 'REPAIR-LOCKED-LATE')

        verdict = compose_verdict(tree_ok, plane_ok, early_car, late_car,
                                  repair)
        body = dict(verdict=verdict, phase=3903, smoke=smoke,
                    prereg='P6B_ISA_TREE_QUANT_PREREG_v1.md',
                    floor=floor, sanity=sanity, geometry=geom,
                    patch=dict(profile=prof, repair=repair_map),
                    gates=dict(onset=ONSET_GATE, carrier=CARRIER_GATE,
                               content=CONTENT_MARGIN, theta=THETA_MARGIN,
                               diff=DIFF_MARGIN, repair=REPAIR_GATE))
        (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {verdict}', flush=True)

        # native-state dump for reuse (采一次多次分析)
        if not smoke:
            dump = {f'ans_L{L}': Hs_ans[L] for L in CHECK_LAYERS}
            dump['em_lstar'] = em
            dump['C0'] = C0
            dump['g_of_l1'] = g_of_l1
            for w in PATCH_WINDOWS:
                dump[f'Dtrue_L{w}'] = Dv[w]['D_true']
                dump[f'Dwrong_L{w}'] = Dv[w]['D_wrong']
            np.savez_compressed(OUT / 'native_states.npz', **dump)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((64, 8)))[0]
    # parent axis orthogonal to within contrasts -> theta 90
    C0 = np.stack([10 * Q[:, 0] + v for v in (-Q[:, 1], np.zeros(64), Q[:, 1])]
                  + [-10 * Q[:, 0] + v
                     for v in (-Q[:, 2], np.zeros(64), Q[:, 2])])
    C0 = C0 - C0.mean(0, keepdims=True)
    gl = np.asarray([0, 0, 0, 1, 1, 1])
    u, Sw, groups = parent_axis_and_within(C0, gl)
    assert abs(min_principal_angle(Sw, u) - 90.0) < 1e-6
    # rank-deficient rows must not contaminate (p6a regression guard)
    assert abs(min_principal_angle(
        np.stack([Q[:, 1], np.zeros(64), Q[:, 2]]), Q[:, 0]) - 90.0) < 1e-6
    w, c, d = cs_stats(C0, gl)
    assert w > 0.99 and c < 0.01, (w, c)
    tn, dn = null_dists(C0, gl, 50, np.random.default_rng(1))
    assert len(tn) == 50 and np.all(np.isfinite(tn)) and np.all(np.isfinite(dn))
    # principal angles
    A = np.stack([Q[:, 0], Q[:, 1]], axis=1)
    B = np.stack([Q[:, 2], Q[:, 3]], axis=1)
    assert abs(principal_angles(A, B).min() - 90.0) < 1e-6
    B2 = np.stack([Q[:, 0], (Q[:, 1] + Q[:, 2]) / np.sqrt(2)], axis=1)
    pa = principal_angles(A, B2)
    assert pa[0] < 1e-4 and abs(pa[1] - 45.0) < 1e-4, pa
    assert abs(principal_angles(A, A).min()) < 1e-9
    # plane null runs
    pn = plane_null(C0, gl, 30, np.random.default_rng(2), 2)
    assert len(pn) == 30 and np.all((pn >= 0) & (pn <= 90))
    # eff rank: two equal singular values -> 2
    assert abs(eff_rank(np.array([2.0, 2.0, 0.0])) - 2.0) < 1e-9
    # carrier gate
    assert carrier_ok(0.5, 0.1, 0.1)
    assert not carrier_ok(0.2, 0.1, 0.1)
    assert not carrier_ok(0.5, 0.45, 0.1)
    assert not carrier_ok(0.5, 0.1, 0.45)
    # verdict composition
    v = compose_verdict(True, False, True, False, 'REPAIR-LOCKED-LATE')
    assert v == 'TREE-ROBUST|PLANES-DISTINCT|EARLY-CARRIER-CONTENT|' \
                'LATE-SCALE-ONLY|REPAIR-LOCKED-LATE', v
    # third_class determinism + constraints
    rows, ents, l1_names = build_rows()
    sib_idx = [i for i, r in enumerate(rows) if r['ptype'] == 'FALSE_SIB']
    for i in sib_idx[:10]:
        cp = third_class(rows, i, l1_names)
        own_g = rows[i]['grp']
        gcp = next(gi for gi, (g, cs) in enumerate(GROUPS.items())
                   if cp in cs)
        assert gcp != own_g and cp != rows[i]['cat'], (i, cp)
    # anchored late scaling identity: per-row renorm keeps direction
    X = rng.standard_normal((5, 16))
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    Y = X / np.maximum(nrm, 1e-12) * (3.0 * nrm)
    assert np.allclose(Y, 3.0 * X)
    # smoke entity subset must cover >=2 classes per L2 group
    keep = {'苹果', '白菜', '轿车', '帆船'}
    cls_of = {e: l1_names[l1] for e, l1 in ents}
    ks = {cls_of[e] for e in keep}
    gs = {next(gi for gi, (g, cs) in enumerate(GROUPS.items()) if c in cs)
          for c in ks}
    assert len(ks) == 4 and gs == {0, 1}, (ks, gs)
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
