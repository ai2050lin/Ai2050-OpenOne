# -*- coding: utf-8 -*-
"""Offline analysis: layer-wise injection-direction retention profile from I1
rehearsal scan-raw (zero GPU, archived native data).

Question: I1 reported color-rival and random directions get actively
counteracted in the write window (per-layer retention ~ +1, no accumulation)
while edible/size/weight directions accumulate freely (~+3.9). Quantify:

  R1. per-layer mean displacement along the injected direction,
      per arm kind, relative to matched base rows.
  R2. retention ratio at key layers: L3 (write-window exit), L12, L22,
      L30 (read window entry), L35 (final).
  R3. suppression specificity: is color suppression layer-localized
      (like C13 B0 early read) or distributed?
  R4. does the retained amount at read-entry predict behavioral flip?

Output: tests/gpt5/result/unaided_colour_i1_offline_suppression_v1/
Marked OFFLINE (no GPU, archived data re-analysis).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5', '.']
from unaided_colour_i1_q4_atlas import KIND_IX, WRITE_WIN  # noqa: E402

SRC = Path('tests/gpt5_temp/unaided_colour_i1_rehearsal/scan-raw.npz')
OUT = Path('tests/gpt5/result/unaided_colour_i1_offline_suppression_v1')
OUT.mkdir(parents=True, exist_ok=True)

z = np.load(SRC)
S, M, P = z['S'], z['M'], z['proj'].astype(np.float32)
groups, case_ids = z['groups'], z['case_ids']

qs = {}
for line in open('tests/gpt5/result/unaided_colour_i1_q4_atlas_v1/questions.jsonl',
                 encoding='utf-8'):
    q = json.loads(line)
    qs[q['case_id']] = q

NLAY = P.shape[1]
KINDS = ['color', 'rnd', 'edible', 'size', 'weight']
KCOL = {k: KIND_IX[k] for k in KINDS}

# matched base rows: same family#qfam#frame key
base_idx = {}
for i, c in enumerate(case_ids):
    if groups[i] == 'base':
        q = qs[c]
        base_idx[f"{q['family']}#{q['qfam']}#{q['frame']}"] = i

result = {'offline': True, 'source': str(SRC), 'n_rows': int(len(case_ids)),
          'per_kind': {}}

for kind in KINDS:
    col = KCOL[kind]
    rows = [i for i in range(len(case_ids)) if groups[i] == 'inj-' + kind
            or (kind == 'rnd' and groups[i].startswith('inj-rnd'))]
    if not rows:
        continue
    prof = np.zeros(NLAY, dtype=np.float64)
    used = 0
    for i in rows:
        q = qs[case_ids[i]]
        key = f"{q['family']}#{q['qfam']}#{q['frame']}"
        b = base_idx.get(key)
        if b is None:
            continue
        prof += P[i, :, col] - P[b, :, col]
        used += 1
    prof /= max(used, 1)
    probes = {'L3_exit': 3, 'L12': 12, 'L22': 22, 'L30_readentry': 30, 'L35_final': 35}
    ret = {k: round(float(prof[v]), 4) for k, v in probes.items()}
    # layer of max |displacement| outside write window (suppression locus)
    lo = max(WRITE_WIN) + 1
    post = prof[lo:]
    locus = int(np.argmax(np.abs(post))) + lo
    result['per_kind'][kind] = {
        'n_used': used,
        'profile_every4': {f'L{l}': round(float(prof[l]), 4) for l in range(0, NLAY, 4)},
        'probes': ret,
        'post_write_max_abs_locus': locus,
        'post_write_max_abs_val': round(float(post[int(np.argmax(np.abs(post)))]), 4),
    }

# R4: does retained direction at read-entry predict flip? use conclusion flips
concl_path = Path('tests/gpt5/result/unaided_colour_i1_q4_atlas_v1/conclusion.json')
if concl_path.exists():
    c = json.load(open(concl_path, encoding='utf-8'))
    result['i1_conclusion_verdict'] = c['verdict']['verdict']

with open(OUT / 'suppression_profile.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=1)

print('=== OFFLINE suppression profile (I1 rehearsal scan-raw) ===')
for kind, d in result['per_kind'].items():
    print(f"[{kind}] n={d['n_used']} probes={d['probes']} "
          f"post_max@L{d['post_write_max_abs_locus']}={d['post_write_max_abs_val']}")
print('saved ->', OUT / 'suppression_profile.json')
