# COLOUR/ARITH_P5X_GLM9_DUALWIN_PREREG_v1 (frozen before launch)

Phase 3884. Model GLM4-9B (local, cuda). Material: P5g few-shot addition
(N=200, seed=38691), ones value classes, counterfactual cj=ci+1.
Machinery: NEW multi-site patch + downstream capture (block-by-block loop,
single forward per arm). Capture self-check gates (cross-row std>0, norm>5).

## Background

P5t/P5w established: ones-subspace patch flip L36=0.875, L38=0.435; natural
cap collapses L34 0.59 -> L38 0.27 while logit-lens margin/top1 saturate.
Open question: is the L38 flip drop (a) a forced transition (downstream
blocks erase/rotate the storage form, so re-imposing the subspace at L38
cannot help), or (b) a passive phenomenon of the natural state (subspace
patching remains effective; the natural state merely leaves the subspace)?

## E2: composite patch arms (alpha=1.0, deltas projected through V)

V36 = colour_space(H36 units classes, r-orthonormalized); V38 likewise at 38.
D_w[i] = V_w V_w^T (Hout_src_w[si] - H_w[i]).

- A36: patch at L36 only (replication anchor; expect ~0.875; <0.6 ->
  REPLICATION-DRIFT, no ledger).
- A38: patch at L38 only (expect ~0.435).
- ACOM: patch at L36, run L37, patch at L38 with V38/D38, run to end.
- ARAND: patch at L36+L38 with random orthonormal Q (d x 16) (control;
  >0.1 -> MACHINERY-FAIL).

## Verdict gates (frozen, in order)

1. f(A36) < 0.6 -> REPLICATION-DRIFT (no ledger).
2. f(ARAND) > 0.1 -> MACHINERY-FAIL (no ledger).
3. f(ACOM) >= f(A36) - 0.05 -> TRANSITION-BYPASS: subspace patching remains
   fully effective across L37-38; the flip drop is a property of the natural
   state, not a forced erasure downstream.
4. f(ACOM) <= f(A38) + 0.05 -> L38-CONFLICT: re-imposing the subspace at the
   readout stage conflicts with formed logits; composite adds nothing.
5. else -> PARTIAL-BYPASS (0.05 < loss < 0.15-equivalent gap).

## E1: patched-run displacement dynamics (descriptive, no gate)

During A36, capture last-position states after blocks 37/38/39. Displacement
d_p(w) = Hpatch_w - Hnat_w. Report ||d_p(w)|| and subspace share
||V36 V36^T d_p|| / ||d_p||, plus logit-lens margin/top1 of patched states.
Interpretation: fast decay of ||d_p|| = active erasure; persistence with
rotating share = form change; persistence with stable share = storage kept.

## Scope limits (declared)

Single seed, single model; ones factor only (tens not tested); patch is
additive projected delta at last position only; L37 capture is one block
after patch (no mid-block resolution).
