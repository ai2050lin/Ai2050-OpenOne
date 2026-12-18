# -*- coding: utf-8 -*-
"""P4275 supp: readout-vs-propagation attribution of the even part.

E_gpu(α) = (dm_rem+dm_inj)/2 conflates (a) pure-readout even
nonlinearity (lse curvature, computable offline) and (b) L31->L33
propagation even terms. E_readout(α) = [margin(hf-αcu) +
margin(hf+αcu)]/2 − margin(hf); E_prop = E_gpu − E_readout.
Also: corrected removal deviation dev_corr = dm_rem@1 − M_sig_rem@1
(the preregistered dev used −S which is NOT the removal signature).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4271_signature as P71
import p4266_reset as P66
import p4077_gemmascale as P77

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4275_collateral')
P4271D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
FAMS = ['家电', '乐器', '服装']
DOSES = [0.25, 0.5, 1.0]
DIRS3 = ['Vpr3', 'Vsh4', 'Vpr1']

_, e2g, es = P77.cloze_rows()
W7, norm_w, eps, cids = P71.load_model_arrays()
rows, gcol = P71.gold_index_vector(es, e2g)
Z = dict(np.load(os.path.join(RES, 'states_final.npz')).items())
hf0 = Z['hfA0'].astype(np.float64)
m0 = P71.margins_from_h(hf0[rows], W7, norm_w, eps, gcol)
fam = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
h31 = np.load(os.path.join(P66.RES, 'captures_A0.npz'))[
    'h31'].astype(np.float64)
rmain = json.load(open(os.path.join(RES, 'report_main.json'),
                       encoding='utf-8'))


def famprof(delta):
    m1 = P71.margins_from_h(hf0[rows] + delta[rows], W7, norm_w, eps,
                            gcol)
    dm = m1 - m0
    return {g: float(dm[fam[g]].mean()) for g in FAMS}


out = {}
for dk in DIRS3:
    u = P71.P66_dirs(h31.shape[1])[dk] if hasattr(P71, 'P66_dirs') \
        else None
    # rebuild direction (same recipe as main)
    import p4275_collateral as P75
    dirs = P75.load_dirs(h31.shape[1])
    u = dirs[dk]
    c = h31 @ u
    sig_r, sig_i = -c[:, None] * u[None, :], +c[:, None] * u[None, :]
    e_readout, e_gpu, e_prop = [], [], []
    msig_rem, gap_corr = [], []
    for a in DOSES:
        mr = famprof(a * sig_r)
        mi = famprof(a * sig_i)
        e_ro = {g: (mr[g] + mi[g]) / 2 for g in FAMS}
        e_readout.append(e_ro)
        ar = rmain['results']['arms'][f'rem_{dk}@{a}']
        ai = rmain['results']['arms'][f'inj_{dk}@{a}']
        e_g = {g: (ar[g] + ai[g]) / 2 for g in FAMS}
        e_gpu.append(e_g)
        e_prop.append({g: e_g[g] - e_ro[g] for g in FAMS})
        msig_rem.append(mr)
        if a == 1.0:
            gap_corr = {g: ar[g] - mr[g] for g in FAMS}
    out[dk] = {
        'E_readout': e_readout, 'E_gpu': e_gpu, 'E_prop': e_prop,
        'M_sig_rem_dose': msig_rem,
        'dev_corr_at1_removal': gap_corr,
        'dev_corr_abs_mean': float(np.mean(
            [abs(v) for v in gap_corr.values()])),
        'E_prop_at1': e_prop[-1],
    }
    print(f'== {dk} ==')
    for i, a in enumerate(DOSES):
        print(f'  a={a}: E_gpu=' +
              ' '.join(f'{g}={e_gpu[i][g]:+.3f}' for g in FAMS) +
              '  E_readout=' +
              ' '.join(f'{g}={e_readout[i][g]:+.3f}' for g in FAMS) +
              '  E_prop=' +
              ' '.join(f'{g}={e_prop[i][g]:+.3f}' for g in FAMS))
    print('  M_sig_rem@1=' +
          ' '.join(f'{g}={msig_rem[-1][g]:+.3f}' for g in FAMS))
    print('  dev_corr@1 (dm_rem - M_sig_rem)=' +
          ' '.join(f'{g}={gap_corr[g]:+.3f}' for g in FAMS))

json.dump(out, open(os.path.join(RES, 'report_supp.json'), 'w',
                    encoding='utf-8'), ensure_ascii=False, indent=1)
print('saved report_supp.json')
