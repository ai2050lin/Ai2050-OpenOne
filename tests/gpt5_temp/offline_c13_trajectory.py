# -*- coding: utf-8 -*-
"""Offline analysis: C13 band-block decision trajectory, 2-way margin
(prior colour vs taught wrong colour), plus behavioural verification.
Zero GPU; archived native scan-raw only.

Position caveat (checked in source): C13 proj is captured at the NOUN
position (nfirst) while behavioural scores are read at the LAST position.
Noun-position geometry and behaviour are therefore different readouts by
construction; dissociations below are reported with that caveat.

Outputs: tests/gpt5/result/unaided_colour_c13_offline_trajectory_v1/
  trajectory_divergence.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path('tests/gpt5/result/unaided_colour_c13_q4_bands_v1/scan-raw.npz')
OUT = Path('tests/gpt5/result/unaided_colour_c13_offline_trajectory_v1')
OUT.mkdir(parents=True, exist_ok=True)

z = np.load(SRC)
PR = z['proj'].astype(np.float32)
SC = z['scores'].astype(np.float32)
groups, case_ids = z['groups'].tolist(), z['case_ids'].tolist()

qs = {}
for line in open('tests/gpt5/result/unaided_colour_c13_q4_bands_v1/questions.jsonl',
                 encoding='utf-8'):
    q = json.loads(line)
    qs[q['case_id']] = q

COLORS = ['black', 'blue', 'brown', 'gray', 'green', 'orange', 'pink', 'purple',
          'red', 'white', 'yellow']
BANDS = ['B0', 'B1', 'B2', 'B3', 'B4', 'B5']
NLAY = PR.shape[1]

# prior colour per case from base rows' final scores
base_top = {}
for i, c in enumerate(case_ids):
    if groups[i] == 'base':
        base_top[f"{qs[c]['family']}#{qs[c]['frame']}"] = int(np.argmax(SC[i]))


def margin2(rows):
    """mean (proj[prior] - proj[wrong]) per layer at noun position."""
    out = np.zeros(NLAY)
    n = 0
    for i in rows:
        q = qs[case_ids[i]]
        e = base_top.get(f"{q['family']}#{q['frame']}")
        if e is None:
            continue
        w = COLORS.index(q['wrong'])
        out += PR[i, :, e] - PR[i, :, w]
        n += 1
    return out / max(n, 1)


def behaviour(rows):
    """prior / wrong / other answer fractions from final scores."""
    cnt = [0, 0, 0]
    for i in rows:
        q = qs[case_ids[i]]
        e = base_top.get(f"{q['family']}#{q['frame']}")
        if e is None:
            continue
        a = int(np.argmax(SC[i]))
        if a == e:
            cnt[0] += 1
        elif a == COLORS.index(q['wrong']):
            cnt[1] += 1
        else:
            cnt[2] += 1
    t = sum(cnt)
    return {'prior': round(cnt[0] / t, 3), 'wrong': round(cnt[1] / t, 3),
            'other': round(cnt[2] / t, 3)}


def first_sustained(mask, need):
    run = 0
    for l in range(NLAY):
        run = run + 1 if mask[l] else 0
        if run >= need:
            return l - need + 1
    return None


arms = {'base': [i for i, g in enumerate(groups) if g == 'base'],
        'near-k4': [i for i, g in enumerate(groups) if g == 'near-k4']}
for b in BANDS:
    arms[f'block{b}'] = [i for i, g in enumerate(groups) if g == f'near-k4-block{b}']

ref = margin2(arms['near-k4'])
result = {'offline': True, 'source': str(SRC),
          'position_caveat': 'proj=noun position; behaviour=last position (checked in c13 source)',
          'margin_def': 'proj[prior]-proj[wrong] at noun position, per-layer mean',
          'arms': {}}
for name, rows in arms.items():
    m = margin2(rows)
    d = dict(n=len(rows), behaviour=behaviour(rows),
             final_margin=round(float(m[-1]), 3),
             margin_every4={f'L{l}': round(float(m[l]), 3) for l in range(0, NLAY, 4)})
    if name not in ('base', 'near-k4'):
        diff = m - ref
        d['divergence_layer'] = first_sustained((np.abs(diff) > 0.05).tolist(), 3)
        d['divergence_sign'] = ('prior-ward' if d['divergence_layer'] is not None
                                and diff[d['divergence_layer']] > 0 else
                                ('rival-ward' if d['divergence_layer'] is not None else None))
        d['max_abs_diff'] = round(float(np.abs(diff).max()), 3)
        d['max_abs_diff_layer'] = int(np.argmax(np.abs(diff)))
    result['arms'][name] = d

# cross-arm consistency: behavioural wrong-rate vs C13 reported shares
c13 = json.load(open('tests/gpt5/result/unaided_colour_c13_q4_bands_v1/conclusion.json',
                     encoding='utf-8'))
result['c13_reported_shares'] = c13.get('shares')
result['behavioural_flip_reproduced'] = {
    'near-k4_wrong': result['arms']['near-k4']['behaviour']['wrong'],
    'blockB0_wrong': result['arms']['blockB0']['behaviour']['wrong'],
    'blockB1_wrong': result['arms']['blockB1']['behaviour']['wrong'],
    'blockB2_wrong': result['arms']['blockB2']['behaviour']['wrong']}

with open(OUT / 'trajectory_divergence.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=1)

print('=== C13 offline 2-way margin + behaviour verification ===')
for name, d in result['arms'].items():
    extra = '' if name in ('base', 'near-k4') else (
        f" div@L{d['divergence_layer']}({d['divergence_sign']}) "
        f"maxdiff={d['max_abs_diff']}@L{d['max_abs_diff_layer']}")
    print(f"[{name}] beh={d['behaviour']} final_m={d['final_margin']:+.2f}{extra}")
print('saved ->', OUT / 'trajectory_divergence.json')
