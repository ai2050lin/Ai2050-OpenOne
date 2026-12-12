# ARITH_P5AB_GLM9_MARGININJ_PREREG_v1 (frozen before launch)

Phase 3888. Model GLM4-9B (local, cuda). Material: P5g few-shot
addition N=200 seed=38671 (identical to P5t/P5w/P5y). Question: P5y
showed logit-lens margin (lg[ci]-lg[cj]) rises from L28 BEFORE carrier
flip peaks at L36. Is the margin direction at L29 a commitment
variable (downstream computation propagates it) or a regulated
correlate (downstream re-derives the answer and removes it)?

## Method (frozen)

Inject delta = beta * s * u_x / ||u_x|| into the answer-position state
after block w, where u_x is the unembedding row of token x (x = cj the
wrong-answer direction, or ci, or a random unit vector), s = median
||W_U row|| over the 100-token table, beta from offline calibration.

Calibration (offline, no forward): v2 amendment after smoke 1 (frozen
before main launch) -- the original beta*s grid was ~40x too weak
(unembedding row norm ~0.57 vs ||H29|| ~40). Delta is now in ABSOLUTE
norm units: delta = k * u_x / ||u_x||, k calibrated PER SITE from grid
{0.5, 1.0, 2.0, 4.0, 8.0, 16.0} -- smallest k with median lens margin
of H_w + delta <= -1.0, independently at L29 and L39. If none
qualifies at a site, use the largest k (gates 3/4 will then fire
MACHINERY-FAIL at that site). Dose arms use 2x the site's k.

## Arms (frozen)

- CJ29 / CJ39: u_cj injection after block 29 / after block 39.
  L39 is the persistence anchor: patch after the last block, no
  downstream computation remains, so its flip measures the pure
  persistence channel (expected ~1.0 by calibration construction).
- CJ29_B2 / CJ39_B2: beta doubled (dose response, descriptive).
- CI29: u_ci injection (descriptive; flip expected 0, floor at
  ceiling).
- RAND29: random unit direction, norm-matched (machinery gate).
- Capture: CJ29 run captures patched states at blocks 29/32/36/38;
  lens margin trajectory (descriptive: does the model restore the
  margin sign by L32/36?).

flip = argmax over the 100-token table == cj (natural floor acc ~1.0,
so flip 0 = model still answers ci).

## Verdict gates (frozen, in order)

1. floor acc < 0.95 -> REPLICATION-DRIFT (no ledger).
2. RAND29 flip > 0.10 -> MACHINERY-FAIL (no ledger).
3. median lens margin of the patched state at site L29 (CJ29) > -0.5
   -> MACHINERY-FAIL (calibration failed to reverse the margin).
4. CJ39 flip < 0.5 -> MACHINERY-FAIL (persistence anchor broken).
5. CJ29 flip >= 0.50 -> MARGIN-COMMITTED (perturbation survives the
   downstream computation: margin direction at L29 behaves as a
   commitment variable).
6. CJ29 flip <= 0.15 -> MARGIN-RESTORED (downstream re-derives ci:
   the early margin state is actively regulated, correlate status).
7. else -> MARGIN-PARTIAL.

## Scope limits (declared)

The injection enters the residual stream, which is also the carrier
medium: MARGIN-COMMITTED is consistent with both "margin commitment"
and "readout-direction carrier persistence"; MARGIN-RESTORED cleanly
refutes a strong early-commitment reading. Single seed/model; cj only
(ones factor); last-position readout.
