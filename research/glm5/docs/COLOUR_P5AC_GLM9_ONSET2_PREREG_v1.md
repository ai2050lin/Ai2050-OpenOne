# COLOUR_P5AC_GLM9_ONSET2_PREREG_v1 (frozen before launch)

Phase 3889. Model GLM4-9B (local, cuda). Material: P5q arm-A
two-object colour (P5H.gen_twoobj, N=200, seed=38681 — identical to
P5q for cross-phase comparability). Question: P5y resolved the
arithmetic gate opening as GRADUAL (L29-32, margin first). Does the
retrieval-domain carrier (P5q: L24 = 0, L32 = 0.845) open gradually
too, with the same margin-first kinematics?

## Measurements (frozen)

Windows (24, 26, 28, 29, 30, 31, 32). Per window (P5q corrected
capture convention, state AFTER block w):
- flip(w): colour-subspace patch, alpha=1.0, per-window source states.
- cap(w): mean ||V V^T d|| / ||d|| over pairs.
- lens(w): margin median lg[ci]-lg[cj] over colour token ids, and
  top1==ci share (natural states).
Capture self-check gates (cross-row std>0, norm>5) per window.

## Verdict gates (frozen, in order)

1. colour floor < 0.8 -> MATERIAL-WEAK (no ledger).
2. |flip(32) - 0.845| > 0.15 -> REPLICATION-DRIFT (no ledger; P5q
   arm-A anchor).
3. flip(24) >= 0.2 -> ONSET-EARLIER.
4. max adjacent jump >= 0.30 -> ONSET-STEP (report jump window).
5. flip(32) >= 0.2 -> ONSET-GRADUAL (report first flip >= 0.2 window).

(No ONSET-DELAYED branch: with anchor gate 2 first, f32 < 0.2 always
trips REPLICATION-DRIFT — P5y selftest lesson applied.)

Descriptive: cap-vs-flip order at onset (geometry-first or
behavior-first); margin trajectory vs flip (margin-first
kinematics replicated?).

## Scope limits (declared)

Single seed/model; arm-A (competition) material only; ci/cj within the
10-colour table; flip is argmax==cj within the colour table.
