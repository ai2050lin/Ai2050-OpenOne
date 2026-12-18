# -*- coding: utf-8 -*-
"""P4272 supp: gate recompute under PREREG v1.1 (corrected rand bound).

v1 factual error: census rand max |S| = 0.9072 (rand4 x 乐器), not
"<0.36" as v1 stated. Recompute G_RAND with bound 1.0 from the SAME
report_raw.json (no GPU rerun). Both verdicts registered.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4272_blindgpu')
FAMS = ['家电', '乐器', '服装']
NOISE_STD_FROZEN = 0.017264342554400038
THR = 3.0 * NOISE_STD_FROZEN
RAND_BOUND_V1 = 0.5
RAND_BOUND_V11 = 1.0
CEN_RAND_MAX = 0.9071588897280704      # rand4 x 乐器 (frozen P4271)

SIGN_CELLS = [('Vpr3', '家电'), ('Vsh4', '乐器'),
              ('Vpr1', '家电'), ('Vpr1', '乐器')]

raw = json.load(open(os.path.join(RES, 'report_raw.json'),
                     encoding='utf-8'))
A = raw['results']['arms']
rand_max = max(max(abs(A[f'rem_rand13'][g]) for g in FAMS),
               max(abs(A[f'inj_rand13'][g]) for g in FAMS))

rem_ok = all(A[f'rem_{dk}'][g] > 0 and abs(A[f'rem_{dk}'][g]) > THR
             for dk, g in SIGN_CELLS)
inj_ok = all(A[f'inj_{dk}'][g] < 0 and abs(A[f'inj_{dk}'][g]) > THR
             for dk, g in SIGN_CELLS)
g_blind = bool(A['rem_Vpr3']['家电'] > THR)


def verdict_for(bound):
    g_rand = bool(rand_max < bound)
    gates = {'G_BLIND': g_blind, 'G_REMSIGN': bool(rem_ok),
             'G_INJSIGN': bool(inj_ok), 'G_RAND': g_rand}
    if all(gates.values()):
        v = 'BLIND_SIGNATURE_CLOSED'
    elif g_blind:
        v = 'BLIND_PRIMARY_ONLY'
    else:
        v = 'BLIND_SIGNATURE_FALSIFIED'
    return gates, v


g1, v1 = verdict_for(RAND_BOUND_V1)
g11, v11 = verdict_for(RAND_BOUND_V11)
assert g1['G_RAND'] is False and g11['G_RAND'] is True
assert abs(rand_max - 0.7370636661847433) < 1e-9, 'rand_max drift'

out = {
    'meta': {'phase': 4272, 'supp': 'gate recompute PREREG v1.1'},
    'correction': {
        'v1_claim': 'rand0-4 census 全部 <0.36',
        'frozen_truth': {'max_census_rand_absS': CEN_RAND_MAX,
                         'cell': 'rand4 x 乐器'},
        'v1_bound': RAND_BOUND_V1, 'v1_1_bound': RAND_BOUND_V11},
    'rand_max_observed': rand_max,
    'rand13_fuzhuang_antisym_sum':
        A['rem_rand13']['服装'] + A['inj_rand13']['服装'],
    'gates_v1': g1, 'verdict_v1': v1,
    'gates_v1_1': g11, 'verdict_v1_1': v11,
    'final_verdict': v11,
    'collateral_masking': {
        'note': 'removal off-target family deviations all negative',
        'cells': {f'rem_{dk}': {g: A[f'rem_{dk}'][g] for g in FAMS}
                  for dk, _ in SIGN_CELLS}},
}
with open(os.path.join(RES, 'report_supp.json'), 'w',
          encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in
                  ('rand_max_observed', 'verdict_v1', 'verdict_v1_1',
                   'final_verdict')}, ensure_ascii=False, indent=1))
