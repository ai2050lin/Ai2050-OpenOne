#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4202 RAND_BASE_RECAL — re-score P4199/P4201 emergence verdicts with the
analytic random baseline E|cos| = sqrt(2/(pi*d)) (frozen in PREREG_v1.md).
Zero GPU: reads frozen report_main.json files only. Original reports untouched.
"""
import hashlib
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4202_rand_base_recal')


def main():
    os.makedirs(OUT, exist_ok=True)
    # frozen thresholds (PREREG)
    ANALYTIC = {'qwen': math.sqrt(2.0 / (math.pi * 5120)),   # 0.0111515
                'glm': math.sqrt(2.0 / (math.pi * 4096))}    # 0.0124684
    GATE = 3.0
    report = {'phase': 4202, 'gate_multiplier': GATE,
              'analytic_baseline': {k: round(v, 7) for k, v in ANALYTIC.items()},
              'gate_abs': {k: round(v * GATE, 7) for k, v in ANALYTIC.items()},
              'formula_anchor': {}}

    # ---- formula validation anchor: P4194 glm measured rand ---------------
    p4194 = json.load(open(os.path.join(RES, 'p4194_align_band_origin',
                                        'report_main.json')))
    meas = None
    for k in ('m_rand_last_layer', 'rand_med', 'm_rand'):
        if k in p4194:
            meas = p4194[k]
            break
    if isinstance(meas, dict):
        vals = [v for v in meas.values() if isinstance(v, (int, float))]
        meas_med = float(sorted(vals)[len(vals) // 2])
    else:
        meas_med = float(meas)
    report['formula_anchor'] = {
        'p4194_measured_rand_med': round(meas_med, 5),
        'analytic_glm': round(ANALYTIC['glm'], 5),
        'abs_diff': round(abs(meas_med - ANALYTIC['glm']), 5),
        'pass': bool(abs(meas_med - ANALYTIC['glm']) < 0.001)}
    print('formula anchor:', report['formula_anchor'])

    # ---- rescoring helper --------------------------------------------------
    DOSES = ['0.125', '0.25', '0.5', '1.0', '2.0', '4.0']

    def rescore(path, model, layers):
        rep = json.load(open(path))
        gate = ANALYTIC[model] * GATE
        table = {}
        neg_emerg, pos_emerg = {}, {}
        for l in layers:
            sm = rep['signed_med'][str(l)]
            rows = {}
            for d in DOSES:
                v = sm[d]
                rows[d] = {'signed_med': v, 'frac_pos':
                           rep['frac_pos'][str(l)].get(d),
                           'passes_3x': bool(abs(v) >= gate),
                           'direction': 'neg' if v < 0 else 'pos'}
                if abs(v) >= gate:
                    (neg_emerg if v < 0 else pos_emerg)[l] = \
                        (neg_emerg.get(l, []) if v < 0 else
                         pos_emerg.get(l, [])) + [d]
            table[l] = rows
        return rep, table, neg_emerg, pos_emerg

    # ---- P4199 (qwen, L34 inject) ------------------------------------------
    rep4, tab4, neg4, pos4 = rescore(
        os.path.join(RES, 'p4199_qwen_align_profile', 'report_main.json'),
        'qwen', range(34, 40))
    d4_all = all(tab4[l]['4.0']['passes_3x'] for l in range(34, 40))
    v4 = 'REPLICATED_ROBUST' if d4_all else 'PARTIAL_DOSAGE'
    print('P4199 neg_emerg:', {l: ds for l, ds in neg4.items()})
    print('P4199 pos_emerg:', pos4, '| d4 all pass:', d4_all, '->', v4)

    # ---- P4201 (qwen, L20 inject) ------------------------------------------
    rep2, tab2, neg2, pos2 = rescore(
        os.path.join(RES, 'p4201_qwen_inject_sens', 'report_main.json'),
        'qwen', range(20, 40))
    tail = [l for l in range(28, 40) if l in neg2]
    near = [l for l in range(20, 28) if l in neg2]
    # near-band saturation: |signed_med| flat across doses (no growth)
    near_growth = {}
    for l in range(20, 28):
        vals = [abs(tab2[l][d]['signed_med']) for d in DOSES]
        near_growth[l] = round(max(vals) / max(min(vals), 1e-9), 2)
    pos_low = {l: ds for l, ds in pos2.items() if '0.125' in ds and l >= 28}
    if len(tail) >= 8:
        v2 = 'TAIL_TRACKING_CONFIRMED'
    else:
        v2 = 'WEAK_TAIL'
    if all(near_growth[l] <= 1.6 for l in range(20, 28)):
        v2 += '_NEAR_SATURATED'
    if pos_low:
        v2 += '_POSITIVE_BAND_CONFIRMED'
    print('P4201 tail neg emerg:', tail)
    print('P4201 near neg emerg:', near, '| near growth ratio:', near_growth)
    print('P4201 low-dose positive emerg (tail):', pos_low, '->', v2)

    # ---- beta re-fit under analytic gating (tail band, P4201) --------------
    import numpy as np
    betas = {}
    xs = np.log(np.array([float(d) for d in DOSES]))
    for l in tail:
        ys = np.log(np.array([max(abs(tab2[l][d]['signed_med']), 1e-9)
                              for d in DOSES]))
        betas[l] = round(float(np.polyfit(xs, ys, 1)[0]), 3)
    print('P4201 tail betas:', betas)

    report['p4199'] = {'verdict_revised': v4, 'neg_emergent': neg4,
                       'pos_emergent': pos4,
                       'd4_all_pass': bool(d4_all),
                       'gate': round(ANALYTIC['qwen'] * GATE, 6)}
    report['p4201'] = {'verdict_revised': v2, 'neg_emergent_tail': tail,
                       'neg_emergent_near': near,
                       'near_growth_ratio': near_growth,
                       'low_dose_pos_emergent': pos_low,
                       'tail_betas': betas,
                       'gate': round(ANALYTIC['qwen'] * GATE, 6)}
    report['note'] = ('original P4199/P4201 verdict fields untouched; '
                      'revisions registered as addenda in MEMO')
    json.dump(report, open(os.path.join(OUT, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved report_main.json')


if __name__ == '__main__':
    main()
