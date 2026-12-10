# -*- coding: utf-8 -*-
"""P6f (3910): cat-span vs entity-span class-readout layer profiles on
the expanded is-a material + cat-side tree-geometry replication (v2).

Arms: selftest | smoke | main
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tests/gpt5')
from p6a_isa_first import capture, entity_mean, r_between  # noqa: E402
from p6c_isa_expanded import (  # noqa: E402
    CHECK_LAYERS, build_rows, spans_of, cat_spans_of)
from p6b_isa_tree_quant import min_principal_angle, sib_vectors  # noqa: E402
from p6c_isa_expanded import parent_axis_and_within_g  # noqa: E402
from p6e_gate_v2 import full_cross  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = Path('tests/gpt5/result/p6f_catspan_profile')
OUT.mkdir(parents=True, exist_ok=True)

N_PERM = 20000
SEED = 39101


def full_cross_cls(C0, gl):
    sib, groups = sib_vectors(C0, gl)
    V = [np.stack(sib[g]).astype(np.float64) for g in groups]
    c = []
    for a in range(len(V)):
        for b in range(a + 1, len(V)):
            c += list(np.abs(V[a] @ V[b].T).ravel())
    return float(np.mean(c))


def selftest():
    rng = np.random.default_rng(0)
    # label semantics: build_rows l1 = entity's true class; cat = probed
    rows, ents, l1_names, group_of = build_rows(True)
    for r in rows[:200]:
        if r['ptype'] == 'TRUE_L1':
            assert r['cat'] == l1_names[r['l1']]
        else:
            # FALSE probes still carry the entity's true class in l1
            assert r['cat'] != l1_names[r['l1']] or r['ptype'] == 'TRUE_L1'
    # r_between sanity: perfect clustering -> 1, random -> ~0
    X = rng.standard_normal((64, 32))
    lab = np.repeat(np.arange(4), 16)
    v = r_between(X, lab.tolist(), list(range(4)))
    assert 0.0 <= v < 0.4, v
    X2 = np.stack([np.full(32, 3.0 * g) + 0.01 * rng.standard_normal(32)
                   for g in lab])
    v2 = r_between(X2, lab.tolist(), list(range(4)))
    assert v2 > 0.9, v2
    # planted cat-side tree passes v2 gate (exact construction)
    rows_x, gl_x = [], []
    for g in range(4):
        for j in range(4):
            rows_x.append((5 + g) * np.eye(64)[g]
                          + (j - 1.5) * 2 * np.eye(64)[4 + g])
            gl_x.append(g)
    Cs = np.stack(rows_x)
    Cs -= Cs.mean(0, keepdims=True)
    gl_x = np.asarray(gl_x)
    u, Sw, _ = parent_axis_and_within_g(Cs, gl_x)
    th = min_principal_angle(Sw, u)
    assert th > 85.0, th
    assert full_cross_cls(Cs, gl_x) < 0.01
    print('selftest ok', flush=True)


def run(smoke=False):
    rows, ents, l1_names, group_of = build_rows(smoke)
    if smoke:
        keep = {i for i, r in enumerate(rows) if r['ptype'] == 'TRUE_L1'}
        rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    model = Engine()
    try:
        tok = model.tok
        spans = spans_of(model, rows)
        cat_spans = cat_spans_of(model, rows)
        prompts = [r['prompt'] for r in rows]
        Hs_span, Hs_cat, Hs_ans, LG, widths, width = capture(
            model, prompts, spans, cat_spans, CHECK_LAYERS)
    finally:
        model.close()

    true_cls = [r['l1'] for r in rows]
    # TRUE_L2 rows probe the GROUP word (cat not in the 16-class table):
    # excluded from the cat profile, kept in the entity profile
    cls_idx = {nm: k for k, nm in enumerate(l1_names)}
    cat_rows = [i for i, r in enumerate(rows) if r['cat'] in cls_idx]
    probe_cls = [cls_idx[rows[i]['cat']] for i in cat_rows]

    r_ent, r_cat = {}, {}
    for L in CHECK_LAYERS:
        em = entity_mean(Hs_span[L], spans)
        cm = entity_mean([Hs_cat[L][i] for i in cat_rows],
                         [cat_spans[i] for i in cat_rows])
        r_ent[L] = r_between(em, true_cls, sorted(set(true_cls)))
        r_cat[L] = r_between(cm, probe_cls, sorted(set(probe_cls)))
    lstar_ent = max(CHECK_LAYERS, key=lambda L: (r_ent[L], L))
    lstar_cat = max(CHECK_LAYERS, key=lambda L: (r_cat[L], L))

    # cat-side tree geometry at l*_cat
    cm_star = entity_mean([Hs_cat[lstar_cat][i] for i in cat_rows],
                          [cat_spans[i] for i in cat_rows])
    C_cat = np.stack([cm_star[np.asarray(probe_cls) == j].mean(0)
                      for j in sorted(set(probe_cls))])
    C_cat = C_cat - C_cat.mean(0, keepdims=True)
    g_of_l1 = np.asarray([group_of[l1_names[j]]
                          for j in sorted(set(probe_cls))])
    u, Sw, _ = parent_axis_and_within_g(C_cat, g_of_l1)
    theta_obs = float(min_principal_angle(Sw, u))
    cross_obs = full_cross_cls(C_cat, g_of_l1)
    rng = np.random.default_rng(SEED)
    thetas, crosses = [], []
    for _ in range(N_PERM if not smoke else 200):
        p = rng.permutation(g_of_l1)
        u2, Sw2, _ = parent_axis_and_within_g(C_cat, p)
        thetas.append(min_principal_angle(Sw2, u2))
        crosses.append(full_cross_cls(C_cat, p))
    thetas = np.asarray(thetas)
    crosses = np.asarray(crosses)
    n95 = float(np.percentile(thetas, 95))
    p_th = float((thetas >= theta_obs - 1e-9).mean())
    c5 = float(np.percentile(crosses, 5))
    cat_tree = theta_obs >= n95 + 5.0 and p_th < 0.01
    supp = cross_obs < c5

    ex = (lstar_cat < lstar_ent) and max(r_cat.values()) > max(r_ent.values())
    verdict = ('EXPLAIN-LATE' if ex else 'NOT-EXPLAINED') + '|' + \
        ('CAT-TREE-ROBUST' if cat_tree else 'CAT-TREE-NULL') + '|' + \
        ('CROSS-SUPPRESSED' if supp else 'CROSS-NOT-SUPPRESSED')
    body = dict(phase=3910, verdict=verdict, smoke=smoke,
                prereg='P6F_CATSPAN_PROFILE_PREREG_v1.md',
                lstar_ent=lstar_ent, lstar_cat=lstar_cat,
                r_ent_max=round(max(r_ent.values()), 4),
                r_cat_max=round(max(r_cat.values()), 4),
                r_ent={str(L): round(v, 4) for L, v in r_ent.items()},
                r_cat={str(L): round(v, 4) for L, v in r_cat.items()},
                cat_tree=dict(theta=round(theta_obs, 2), n95=round(n95, 2),
                              p=round(p_th, 5), cross=round(cross_obs, 4),
                              cross5=round(c5, 4), gate=bool(cat_tree),
                              supp=bool(supp)))
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    if not smoke:
        np.savez(OUT / 'native_states_cat.npz', C0_cat=C_cat,
                 g_of_l1=g_of_l1, theta_null=thetas, cross_null=crosses)
    print(f'l*_ent={lstar_ent} (r={max(r_ent.values()):.4f}) '
          f'l*_cat={lstar_cat} (r={max(r_cat.values()):.4f})', flush=True)
    print(f'cat-tree: theta={theta_obs:.2f} n95={n95:.2f} p={p_th:.5f} '
          f'cross={cross_obs:.4f} c5={c5:.4f}', flush=True)
    print('VERDICT:', verdict, flush=True)
    return body


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    {'selftest': selftest, 'smoke': lambda: run(True),
     'main': lambda: run(False)}[arm]()
