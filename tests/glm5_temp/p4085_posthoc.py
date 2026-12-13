# -*- coding: utf-8 -*-
"""P4085 post-hoc exploratory: true-vs-wrong classword logit decomposition
of the de-axis gain (NOT part of preregistered gates).
"""
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
import p4085_gmech as P85  # noqa: E402
import p4077_gemmascale as P77  # noqa: E402

model, prompts_meta, es_rows, u31, Wc, cids = P85.build()
L0, _, _, hfin0 = P85.run_arm_states(model, prompts_meta, 'none',
                                     None, 0.0, 31)
LA, _, _, hfinA = P85.run_arm_states(model, prompts_meta, 'axis',
                                     u31, 0.4, 31)
mb = P77.cloze_margins(L0, es_rows, None)
ma = P77.cloze_margins(LA, es_rows, None)
dm = ma - mb
print(f'dm mean={dm.mean():+.4f}')

# per-prompt true/wrong logits from the two arms
ci_of = [P77.PARENTS.index(r['g_true']) for r in es_rows for _ in r['rows']]
rows_flat = [row for r in es_rows for row in r['rows']]
cand = np.array(cids)
lt0 = L0[rows_flat][:, cand]   # (252, 7) true-axis logits, A0
ltA = LA[rows_flat][:, cand]
dlt = ltA - lt0                # per-candidate logit change
true_dlt = dlt[np.arange(len(dlt)), ci_of]
wrong_mask = np.ones_like(dlt, dtype=bool)
wrong_mask[np.arange(len(dlt)), ci_of] = False
wrong_dlt = dlt[wrong_mask].reshape(len(dlt), 6)

print(f'true-classword logit change: mean={true_dlt.mean():+.4f} '
      f'med={np.median(true_dlt):+.4f} pos_rate={(true_dlt>0).mean():.3f}')
print(f'wrong-classword logit change: mean={wrong_dlt.mean():+.4f} '
      f'med={np.median(wrong_dlt):+.4f} pos_rate={(wrong_dlt>0).mean():.3f}')

# margin gain decomposition: dm ~ d(true) - d(wrong max)
dm_prompt = np.array([dm[r['e_idx']] for r in
                      ({'e_idx': i} for i, r in enumerate(es_rows)
                       for _ in r['rows'])])
wrong_max0 = lt0[wrong_mask].reshape(len(dlt), 6).max(axis=1)
wrong_maxA = ltA[wrong_mask].reshape(len(dlt), 6).max(axis=1)
comp_true = true_dlt
comp_wrong = -(wrong_maxA - wrong_max0)
print(f'decomp per prompt: dm={dm_prompt.mean():+.4f} '
      f'true_part={comp_true.mean():+.4f} '
      f'wrong_separation_part={comp_wrong.mean():+.4f}')
# per-prompt: margin gain driven by true uplift or wrong suppression?
lo = dm_prompt > 0
print(f'gained prompts n={lo.sum()}: true_part={comp_true[lo].mean():+.4f} '
      f'wrong_sep={comp_wrong[lo].mean():+.4f}')
print(f'lost prompts n={(~lo).sum()}: true_part={comp_true[~lo].mean():+.4f} '
      f'wrong_sep={comp_wrong[~lo].mean():+.4f}')

# projection sign rates: de-axis displacement toward each classword
dh = hfinA.astype(np.float64) - hfin0.astype(np.float64)
Wc64 = Wc.astype(np.float64)
Wc64 = Wc64 / np.linalg.norm(Wc64, axis=1, keepdims=True)
pr = dh[rows_flat] @ Wc64.T   # (252, 7) displacement projections
print('displacement sign rate per classword position:')
for j, g in enumerate(P77.PARENTS):
    print(f'  {g}: {(pr[:, j] > 0).mean():.3f}')
print(f'true pos rate={(pr[np.arange(len(pr)), ci_of] > 0).mean():.3f} '
      f'wrong pos rate={(pr[wrong_mask.reshape(pr.shape)] > 0).mean():.3f}')
