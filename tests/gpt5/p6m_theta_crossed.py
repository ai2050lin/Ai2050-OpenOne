"""P6m (3920): theta gate on the crossed cells C/D from P6l.

Question: does the vocabulary also drive theta significance (P6e v2
gate), i.e. is the theta material-dependence (P6h TREE-NONREPLICATED)
rooted in the same lexical-embedding geometry that drives the late
r-profile (P6l VOCAB-DRIVEN)?

Cells A/B keep their frozen theta numbers (P6c: theta=69.52 p=0.005 sig;
P6h: theta=61.67 p=0.025 ns).  Cells C/D run capture_fixed + v2 gate
with the same dual null seeds (39142/39143) as P6h.

verdicts: FLOOR-WEAK | READOUT-ABSENT | VOCAB-CONGRUENT |
THETA-DISSOCIATED | INCONGRUENT-OTHER | C-D-BOTH-NULL | C-D-BOTH-SIG
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

from kv_bf_glm9 import Engine  # noqa: E402
import p6c_isa_expanded as p6c  # noqa: E402
import p6h_seed_replication as p6h  # noqa: E402
from p6a_isa_first import entity_mean, r_between  # noqa: E402
from p6b_isa_tree_quant import (min_principal_angle, plane_basis,  # noqa: E402
                                principal_angles, plane_null, eff_rank)
from p6e_gate_v2 import full_cross  # noqa: E402
from p6l_factor_profile import (build_rows, ent_spans_of, cat_spans_of,  # noqa: E402
                                VOCAB, FEWS, OUT as P6L_OUT)

OUT = Path('tests/gpt5/result/p6m_theta_crossed')
OUT.mkdir(parents=True, exist_ok=True)
CHECK_LAYERS = p6h.CHECK_LAYERS
FLOOR_GATE = p6h.FLOOR_GATE
R_L1_GATE = p6h.R_L1_GATE
THETA_MARGIN = p6h.THETA_MARGIN      # 5.0
P_TH_GATE = p6h.P_TH_GATE            # 0.01
NULL_SEEDS = p6h.NULL_SEEDS          # (39142, 39143)
N_PERM = p6h.N_PERM                  # 20000
N_PERM_SMOKE = p6h.N_PERM_SMOKE

CELLS = {'C': ('h', 'c'), 'D': ('c', 'h')}
FROZEN_THETA = {  # cell -> (theta_obs, p, sig) from frozen reports
    'A': (69.52, 0.00495, True),    # P6c 3907
    'B': (61.67, 0.0246, False),    # P6h 3914 (seed 39142)
}


def main(smoke=False):
    model = Engine()
    n_perm = N_PERM_SMOKE if smoke else N_PERM
    res = {}
    for tag, (vk, fk) in CELLS.items():
        rows, _, l1_names, group_of_l1 = build_rows(VOCAB[vk], FEWS[fk],
                                                    smoke)
        prompts = [r['prompt'] for r in rows]
        esp = ent_spans_of(model, rows, FEWS[fk])
        csp = cat_spans_of(model, rows, FEWS[fk])
        Hs_span, Hs_cat, Hs_ans, LG, widths, width = p6h.capture_fixed(
            model, prompts, esp, csp, CHECK_LAYERS)
        yi, ni = p6h.answer_tokens(model)
        two = LG[:, [yi, ni]]
        yes = two.argmax(-1) == 0
        cells = {}
        for pt in ('TRUE_L1', 'TRUE_L2', 'FALSE_SIB', 'FALSE_CROSS'):
            idx = [i for i, r in enumerate(rows) if r['ptype'] == pt]
            want = pt.startswith('TRUE')
            cells[pt] = round(float(np.mean(yes[idx] == want)), 4)
        fmin = min(cells.values())
        print(f'floor {tag}: min={fmin}', flush=True)
        if fmin < FLOOR_GATE:
            body = dict(verdict='FLOOR-WEAK', phase=3920, smoke=smoke,
                        cell=tag, floor=cells)
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: FLOOR-WEAK', flush=True)
            model.close()
            return body
        l1_labels = [r['l1'] for r in rows]
        r_raw = {L: float(r_between(entity_mean(Hs_span[L], esp),
                                    l1_labels, sorted(set(l1_labels))))
                 for L in CHECK_LAYERS}
        lstar = max(CHECK_LAYERS, key=lambda L: (r_raw[L], L))
        if r_raw[lstar] < R_L1_GATE:
            body = dict(verdict='READOUT-ABSENT', phase=3920, smoke=smoke,
                        cell=tag, r_scan={str(L): round(v, 4) for L, v
                                          in r_raw.items()})
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: READOUT-ABSENT', flush=True)
            model.close()
            return body

        # v2 gate at lstar
        em = entity_mean(Hs_span[lstar], esp)
        present = sorted(set(l1_labels))
        C = np.stack([em[np.asarray(l1_labels) == j].mean(0)
                      for j in present])
        C0 = C - C.mean(0, keepdims=True)
        g_of_l1 = np.asarray([group_of_l1[l1_names[j]] for j in present])
        u, Sw, groups = p6h.parent_axis_and_within_g(C0, g_of_l1)
        theta_obs = float(min_principal_angle(Sw, u))
        cross_obs = float(full_cross(C0, g_of_l1))
        print(f'{tag}: l*={lstar} theta_obs={theta_obs:.2f} '
              f'cross_obs={cross_obs:.4f}', flush=True)
        seeds_report, tree_flags, supp_flags = {}, [], []
        for ns in NULL_SEEDS:
            th_n, cr_n = p6h.null_gen_v2(C0, g_of_l1, ns, n_perm)
            n95 = float(np.percentile(th_n, 95))
            c5 = float(np.percentile(cr_n, 5))
            p_th = float((th_n >= theta_obs - 1e-9).mean())
            tree = (theta_obs >= n95 + THETA_MARGIN) and (p_th < P_TH_GATE)
            supp = cross_obs < c5
            tree_flags.append(tree)
            supp_flags.append(supp)
            seeds_report[f'seed{ns}'] = dict(
                n95=round(n95, 2), p_theta=round(p_th, 5),
                cross5=round(c5, 4), tree=bool(tree), supp=bool(supp))
            print(f'-- null seed {ns}: n95={n95:.2f} p={p_th:.5f} '
                  f'tree={tree} supp={supp}', flush=True)
        planes, spectra = {}, {}
        for g in groups:
            cells_g = C0[g_of_l1 == g]
            gm = cells_g.mean(0)
            Swg = np.stack([c - gm for c in cells_g])
            B, S = plane_basis(Swg, 3)
            planes[g] = B
            spectra[g] = [round(float(x), 3) for x in S]
        pang = {}
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ga, gb = groups[a], groups[b]
                ang = principal_angles(planes[ga], planes[gb])
                pang[f'{ga}-{gb}'] = [round(float(x), 1) for x in ang[:3]]
        pang_null = plane_null(C0, g_of_l1,
                               N_PERM_SMOKE if smoke else 5000,
                               np.random.default_rng(39201), 3)
        pang_n5 = float(np.percentile(pang_null, 5))
        res[tag] = dict(lstar=int(lstar),
                        r_scan={str(L): round(v, 4) for L, v
                                in r_raw.items()},
                        r_l1=round(r_raw[lstar], 4),
                        theta_obs=round(theta_obs, 2),
                        cross_obs=round(cross_obs, 4),
                        seeds=seeds_report,
                        theta_sig=bool(all(tree_flags)),
                        supp=bool(all(supp_flags)),
                        plane_pairs=pang, plane_null5=round(pang_n5, 2),
                        eff_rank={g: round(eff_rank(spectra[g]), 2)
                                  for g in groups})
    model.close()

    sigC, sigD = res['C']['theta_sig'], res['D']['theta_sig']
    if sigD and not sigC:
        v = 'VOCAB-CONGRUENT'
    elif not sigD and sigC:
        v = 'INCONGRUENT-OTHER'
    elif not sigD and not sigC:
        v = 'C-D-BOTH-NULL'
    else:
        v = 'C-D-BOTH-SIG'
    frozen = {k: dict(theta=t[0], p=t[1], sig=t[2])
              for k, t in FROZEN_THETA.items()}
    body = dict(verdict=v, phase=3920, smoke=smoke,
                prereg='research/glm5/docs/P6M_THETA_CROSSED_PREREG_v1.md',
                frozen=frozen, cells=res)
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    for tag in ('C', 'D'):
        r = res[tag]
        print(f"{tag}: theta={r['theta_obs']} sig={r['theta_sig']} "
              f"supp={r['supp']} l*={r['lstar']} r_l1={r['r_l1']}",
              flush=True)
    print(f'VERDICT: {v}', flush=True)
    return body


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        # material counts per crossed cell
        for vk in ('c', 'h'):
            rows, _, l1n, gof = build_rows(VOCAB[vk], FEWS['c'])
            assert len(rows) == 1088 and len(l1n) == 16
            for j, nm in enumerate(l1n):
                assert gof[nm] in (0, 1, 2, 3)
        # frozen theta table sanity
        assert FROZEN_THETA['A'][2] and not FROZEN_THETA['B'][2]
        # gate logic
        def v2(theta, n95, p):
            return (theta >= n95 + THETA_MARGIN) and (p < P_TH_GATE)
        assert v2(70.0, 60.0, 0.005) and not v2(62.0, 60.0, 0.02)
        assert not v2(66.0, 62.0, 0.005)   # margin fail
        assert not v2(70.0, 60.0, 0.02)    # p fail
        print('selftest ok', flush=True)
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
