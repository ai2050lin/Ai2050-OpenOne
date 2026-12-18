# -*- coding: utf-8 -*-
"""P4325 - ledger three-factor separation (zero GPU).

PREREG v1 (frozen 2026-12-16 15:58, tests/glm5/p4325_PREREG_v1.md).
Tabulates the five-model slot ledger, computes the four preregistered
contrasts plus the gemma residual outlier, decides the dominant factor,
and tests the INV_EFFDIM3 invariant.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
RES = os.path.join(HERE, 'result', 'p4325_threefactor')
os.makedirs(RES, exist_ok=True)

MODELS = [
    # key, report path, family, gen, params_B, tie, arch note
    ('glm4-9b', 'result/p4284_element_factorial/report_main.json',
     'glm', 1, 9.4, False, 'swiglu-l2'),
    ('qwen3-14b', 'result/p4305_qelem_factorial/report_main.json',
     'qwen3', 3, 14.8, False, 'std'),
    ('gemma3-4b', 'result/p4306_gelem_factorial/report_main.json',
     'gemma3', 3, 3.9, None, 'sandwich-norm'),
    ('qwen3-4b', 'result/p4320_scale_third_point/report_q4.json',
     'qwen3', 3, 4.0, True, 'std'),
    ('qwen2-7b', 'result/p4320_scale_third_point/report_q7.json',
     'qwen2', 2, 7.6, False, 'std'),
]


def load_rows():
    rows = []
    for key, rp, fam, gen, pb, tie, arch in MODELS:
        r = json.load(open(os.path.join(HERE, rp), encoding='utf-8'))
        k = r['frac_main']['k']
        res = r['frac_res']
        rows.append(dict(model=key, family=fam, gen=gen, params_B=pb,
                         tie=tie, arch=arch, k=k, res=res,
                         eff_dim=r['dirsets']['k@late']['eff_dim']))
    return rows


def selftest():
    rows = load_rows()
    assert len(rows) == 5
    d = {r['model']: r for r in rows}
    # PREREG hand-computed contrasts (rounded to report precision)
    assert abs(d['glm4-9b']['k'] - 0.4911) < 5e-4
    assert abs(d['qwen3-4b']['k'] - 0.5829) < 5e-4
    assert abs(d['gemma3-4b']['k'] - 0.2343) < 5e-4
    assert abs(d['qwen2-7b']['k'] - 0.4800) < 5e-4
    assert abs(d['qwen3-14b']['k'] - 0.5376) < 5e-4
    # interp arithmetic trap
    c3 = d['qwen3-4b']['k'] + (d['qwen3-14b']['k'] - d['qwen3-4b']['k']) \
        * (7.0 - 4.0) / (14.0 - 4.0) - d['qwen2-7b']['k']
    assert abs(c3 - 0.0894) < 5e-3, c3
    c3log = d['qwen3-4b']['k'] + (d['qwen3-14b']['k'] - d['qwen3-4b']['k']) \
        * np.log(7.0 / 4.0) / np.log(14.0 / 4.0) - d['qwen2-7b']['k']
    assert abs(c3log - 0.0790) < 5e-3, c3log
    print('P4325 selftest PASS')


def main():
    rows = load_rows()
    d = {r['model']: r for r in rows}
    C1 = d['qwen3-4b']['k'] - d['gemma3-4b']['k']
    C2 = d['qwen3-14b']['k'] - d['qwen3-4b']['k']
    C3 = d['qwen3-4b']['k'] + (d['qwen3-14b']['k'] - d['qwen3-4b']['k']) \
        * (7.0 - 4.0) / (14.0 - 4.0) - d['qwen2-7b']['k']
    C3log = d['qwen3-4b']['k'] + (d['qwen3-14b']['k'] - d['qwen3-4b']['k']) \
        * np.log(7.0 / 4.0) / np.log(14.0 / 4.0) - d['qwen2-7b']['k']
    C4 = d['glm4-9b']['k'] - d['qwen2-7b']['k']
    contrasts = {'C1_family_at_4b': round(C1, 4),
                 'C2_scale_within_qwen3': round(C2, 4),
                 'C3_gen_at_7b_linear': round(C3, 4),
                 'C3_gen_at_7b_logscale': round(C3log, 4),
                 'C4_family_at_mid': round(C4, 4)}
    resid_range = (round(min(r['res'] for r in rows), 4),
                   round(max(r['res'] for r in rows), 4))
    gemma_outlier = d['gemma3-4b']['res'] > 2.5 * max(
        r['res'] for r in rows if r['model'] != 'gemma3-4b')
    ed = [r['eff_dim'] for r in rows]
    eff_spread = round(max(ed) - min(ed), 4)
    inv_ok = eff_spread <= 0.2
    cands = {'C1_family': abs(C1), 'C2_scale': abs(C2),
             'C3_gen': abs(C3), 'C4_family_mid': abs(C4)}
    top = max(cands, key=cands.get)
    second = sorted(cands.values())[-2]
    if cands[top] > 2 * second:
        name = top.split('_')[0] if not top.startswith('C1') else 'FAMILY'
        verdict = f'THREEFACT_{name.upper()}_DOMINANT'
    else:
        verdict = 'THREEFACT_UNRESOLVED'
    out = dict(verdict=verdict, contrasts=contrasts,
               rows=[{k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in r.items()} for r in rows],
               gemma_residual_outlier=bool(gemma_outlier),
               residual_range=resid_range,
               inv_effdim3=dict(spread=eff_spread,
                                gate=0.2, ok=bool(inv_ok)),
               prereg_sha=PREREG_SHA)
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('VERDICT', verdict)
    print('contrasts', contrasts)
    print('eff_dim spread', eff_spread, 'INV_EFFDIM3 ok =', inv_ok)
    print('gemma residual outlier =', gemma_outlier, resid_range)


if __name__ == '__main__':
    PREREG_SHA = hashlib.sha256(open(os.path.join(
        HERE, 'p4325_PREREG_v1.md'), 'rb').read()).hexdigest()
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
    print('SCRIPT_EXIT 0')
