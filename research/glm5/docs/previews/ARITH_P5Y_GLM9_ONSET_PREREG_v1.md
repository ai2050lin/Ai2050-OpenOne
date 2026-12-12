# ARITH_P5Y_GLM9_ONSET_PREREG_v1 (frozen before launch)

Phase 3885. Model GLM4-9B (local, cuda). Material: P5g few-shot addition
(N=200, seed=38671 — identical to P5t/P5w for cross-phase comparability).
Windows (26, 28, 29, 30, 31, 32). Per-window ones-subspace patch flip
(P5w machinery: per-window source capture convention), cap, logit-lens
margin/top1. Capture self-check gates (cross-row std>0, norm>5).

## Background

P5t: ones flip L32=0.550, L36=0.875. P5w: cap peaks L34 0.59 then collapses.
The gate-opening interval L28-L32 is unresolved: P5q (two-object colour)
showed L24=0 then L32=0.845 — a sharp opening somewhere in L24-L32. This
phase resolves WHERE the arithmetic carrier switches on and whether cap
(geometry) rises before flip (behavior).

## Measurements (frozen)

- flip(w): ones-subspace patch at w, alpha=1.0, deltas projected, per-window
  source states (P5w convention).
- cap(w): mean ||V_w V_w^T d|| / ||d|| over pairs, d = Hout_src_w - H_w.
- lens(w): margin median lg[ci]-lg[cj], top1==ci share (natural states).

## Verdict gates (frozen, in order)

1. |flip(32) - 0.550| > 0.15 -> REPLICATION-DRIFT (no ledger; P5t anchor).
2. flip(26) >= 0.2 -> ONSET-EARLIER (gate opens before L26).
3. max adjacent jump j* >= 0.30 -> ONSET-STEP (localized at window w*,
   report w* = argmax jump; a jump into the L32 anchor window counts as
   STEP at w*=32).
4. flip(32) >= 0.2 -> ONSET-GRADUAL (spread rise, report onset = first
   window with flip >= 0.2).

(Note: ONSET-DELAYED was dropped at selftest — unreachable under gates
1-3: f32 >= 0.40 with f31 < 0.2 always yields jump >= 0.30, i.e. STEP.)

Descriptive: cap vs flip order (geometry-first or behavior-first at onset);
lens margin trajectory.

## Scope limits (declared)

Single seed/model; ones factor only; last-position readout; flip is
argmax==cj within the 100-token table.
