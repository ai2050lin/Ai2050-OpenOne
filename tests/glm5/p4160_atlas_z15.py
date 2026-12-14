"""P4160 - head-atlas z>=1.5 rescan (offline, frozen matrices only).

Loads P4131 frozen per-head med-z matrices (F_sem/F_evt/F_syn_t/F_syn_n
direct (40,32); F_cls = median over 360 frozen random dirs of P4086
z_attn.npy). G-R0 freeze check: cells at z>=2.0 must reproduce the atlas
v1 roster. G-R1: new candidates at z>=1.5 (cells not in atlas v1).
No GPU. Verdict: ATLAS_Z15_RESCAN_{n_new}NEW.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RES = os.path.join(HERE, 'result', 'p4160_atlas_z15')

FAMILIES = ['F_cls', 'F_sem', 'F_evt', 'F_syn_t', 'F_syn_n']
Z_RESCAN = 1.5
Z_FREEZE = 2.0


def cells_at(z, thr, F):
    """cell names (L{layer}h{head}) where any family z >= thr, with
    per-family z dict."""
    out = {}
    L, H, _ = z.shape
    for l in range(L):
        for h in range(H):
            vals = {f: float(z[l, h, i]) for i, f in enumerate(F)}
            hit = [f for f, v in vals.items() if v >= thr]
            if hit:
                out[f'L{l}h{h}'] = {   # 0-based: ledger convention (P4131/4141)
                    'z': {f: round(v, 3) for f, v in vals.items()},
                    'families_hit': hit,
                    'z_max': round(max(vals.values()), 3)}
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    mats = []
    for fam in FAMILIES:
        if fam == 'F_cls':
            za = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4086_attnprobe', 'z_attn.npy'))
            m = np.median(za, axis=0)          # (40, 32)
        else:
            m = np.load(os.path.join(HERE, 'result', 'p4131_head_atlas_a',
                                     f'z_head_{fam}.npy'))
        assert m.shape == (40, 32), (fam, m.shape)
        mats.append(m)
    z = np.stack(mats, axis=-1)                # (40, 32, 5)

    led = json.load(open(os.path.join(HERE, 'result', 'p4141_head_stage_c',
                                      'head_atlas_v1.json'),
                         encoding='utf-8'))
    atlas_cells = set(led['ledger']['seeds'] and
                      [c['cell'] for c in led['ledger']['seeds']])
    atlas_cells |= set(led['ledger']['new_candidates'].keys())
    print(f'atlas v1 cells: {len(atlas_cells)} -> {sorted(atlas_cells)}')

    frozen = cells_at(z, Z_FREEZE, FAMILIES)
    g_r0_cells = set(frozen.keys())
    # freeze check: all atlas v1 cells hit at z>=2.0 in their hit family
    missing = []
    for c in sorted(atlas_cells):
        if c not in g_r0_cells:
            missing.append(c)
    # P4137 Stage B downgraded own-family reproduction; the freeze check is
    # on the ORIGINAL P4131 matrices, so expect exact match modulo ledger
    # edits. Report both directions.
    extra = sorted(g_r0_cells - atlas_cells)
    print(f'z>=2.0 cells: {len(g_r0_cells)}; atlas missing: {missing}; '
          f'extra vs ledger: {extra}')

    rescan = cells_at(z, Z_RESCAN, FAMILIES)
    new = {c: v for c, v in rescan.items() if c not in atlas_cells}
    per_fam_counts = {}
    for f in FAMILIES:
        per_fam_counts[f] = sum(1 for v in rescan.values()
                                if f in v['families_hit'])
    new_sorted = dict(sorted(new.items(),
                             key=lambda kv: -kv[1]['z_max']))
    report = {
        'phase': 4160, 'type': 'atlas_z15_rescan_offline', 'gpu': False,
        'z_rescan': Z_RESCAN, 'z_freeze': Z_FREEZE,
        'sources': {'F_cls': 'p4086 z_attn.npy median over 360 dirs',
                    'others': 'p4131 z_head_F_*.npy frozen'},
        'atlas_v1_cells': sorted(atlas_cells),
        'G_R0_freeze': {'z20_cells': sorted(g_r0_cells),
                        'atlas_missing_at_z20': missing,
                        'extra_vs_ledger': extra,
                        'pass': bool(len(missing) == 0)},
        'n_cells_at_1p5': len(rescan),
        'per_family_hit_counts_1p5': per_fam_counts,
        'new_candidates_1p5': new_sorted,
        'n_new': len(new_sorted),
        'note': 'cell names 0-based (ledger convention); all cells (old+new) carry P4150 readout-hypothesis prior; '
                'new candidates pending KO classification'}
    verdict = f'ATLAS_Z15_RESCAN_{len(new_sorted)}NEW'
    report['verdict'] = verdict
    with open(os.path.join(RES, 'report_rescan.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False, default=bool)
    print('per-family hits@1.5:', per_fam_counts)
    print('new candidates:')
    for c, v in list(new_sorted.items())[:25]:
        print(' ', c, v['z_max'], v['families_hit'])
    print('VERDICT:', verdict)


if __name__ == '__main__':
    sys.exit(main())
