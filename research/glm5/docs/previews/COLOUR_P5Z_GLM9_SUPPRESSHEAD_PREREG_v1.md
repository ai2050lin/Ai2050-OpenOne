# COLOUR_P5Z_GLM9_SUPPRESSHEAD_PREREG_v1 (frozen before launch)

Phase 3886. Model GLM4-9B (local, cuda). Material: P3i gen_material_v2,
single-ask rows only (P5o material, n~198). Blocks (2, 4, 6, 8). Capture via
P5C.forward_attn_capture (answer-row attention probs, per-head preserved).

## Background

P5o/P5r established word-class suppression of attribute-value tokens at
L2-L8 (asked ratio vs leave-span-out kernel 0.02-0.30, deepest at L4
0.019) and ask-conditioned attraction only from L20-24. Open: is early
suppression carried by a small head set (localized) or distributed?

## E1: per-head ranking (frozen)

Per head h and block b: distance vector v_ih[d] = mass of head h at
distance d (d = nv-1-p); per-head leave-span-out kernel (pooled over rows,
moving window +/-2, fallback +2 steps); ratio_asked(b,h) = median_i
obs_ih/pred_ih over asked value span; ratio_unasked(b,h) likewise over
pooled unasked attribute value spans. Suppression score = mean over
b in {2,4,6,8} of ratio_asked. Report top-10 lowest + head-mean
replication anchors.

## E2: head-output ablation (frozen)

Ablation set Z = 6 heads with lowest suppression score (pooled L2-8).
Mechanism: zero attention output slice z[..., h*128:(h+1)*128] at each
block in {2,4,6,8} for heads in Z (layout B,T,H,D head-major; a wrong
layout would corrupt and be caught by gates 2/3).

- Rerun capture -> asked ratio (head-mean, P5o.asked_ratio reused) at L4
  and L8; rerun final forward -> answer flip (argmax == answer token).
- Control: 6 random heads (same blocks), same protocol.

## Verdict gates (frozen, in order)

1. natural ratio_L4 >= 0.5 -> REPLICATION-DRIFT (P5o anchor 0.019).
2. control lift_L4 >= 0.10 -> MACHINERY-FAIL (random ablation must not lift).
3. ablated lift_L4 >= 0.10 and |dflip| <= 0.05 -> SUPPRESSION-HEADS-LOCALIZED
   (early suppression is carried by a small head set; behaviorally inert
   for the answer channel at this depth).
4. lift >= 0.10 and |dflip| > 0.05 -> SUPPRESSION-BEHAVIOUR-COUPLED.
5. else -> SUPPRESSION-DIFFUSE (head ablation insufficient).

## Scope limits (declared)

Single seed/model/material; K=6 frozen; ablation zeroing (not mean-
replacement); downstream recomputation may redistribute suppression to
other heads (lift is the collective-circuit test, not per-head necessity).
