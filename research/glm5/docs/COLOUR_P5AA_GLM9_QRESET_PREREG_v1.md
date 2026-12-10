# COLOUR_P5AA_GLM9_QRESET_PREREG_v1 (frozen before launch)

Phase 3887. Model GLM4-9B (local, cuda). Material: gen_material_v2
single-ask rows (P5o/P5z material, n=198). Question: is the early
lexeme-class attention suppression (P5o/P5r/P5z) carried by the
ANSWER-POSITION residual state (query side) or written into the lexeme
positions' keys (key side)?

## Mechanism premise (from causal masking isolation)

The answer position is the last token. With causal masking, no other
position reads it, so resetting the answer-position residual state
leaves every key/value untouched: the intervention acts ONLY on the
query side. If suppression lives in the query-side state, resetting to
the bare token embedding (context-free query) removes it and the
asked-ratio returns toward kernel level (ratio ~1). If suppression
lives in the keys, the context-free query still cannot attend the
lexeme spans and the ratio stays near the P5o anchor.

## Arms (frozen)

- NAT: no reset (anchor; P5o profile L2 0.086 / L4 0.019 / L6 0.251 /
  L8 0.280).
- RESET-ALL: overwrite xb[:, -1] with embed_tokens(last token id) at
  the input of blocks {2, 4, 6, 8}; ratio measured at L2/4/6/8 — each
  measured block's query is a freshly reset (context-free) state.
- RESET-EARLY: reset at block-0 input only; ratio at L2/4/6/8 measures
  how fast suppression re-derives from context reading (kinetics).

## Measurements (frozen)

- P5O.asked_ratio head-mean ratio at blocks 2/4/6/8 per arm.
- answer flip (argmax==asked_val) per arm (descriptive; reset is
  expected to break the answer).
- reset-effect gate: mean over rows of max_t |pr_reset - pr_nat| at L2
  must be > 0.01 (reset must change queries).

## Verdict gates (frozen, in order)

1. NAT ratio at L4 >= 0.5 -> REPLICATION-DRIFT (no ledger).
2. reset-effect gate fails -> MACHINERY-FAIL (no ledger).
3. lift_all = mean(ratio L4, L8 under RESET-ALL) - NAT_L4 >= 0.30
   -> QUERY-SIDE-CONFIRMED.
4. lift_all < 0.10 -> KEY-SIDE-REPEL.
5. else -> MIXED-STATE.

Descriptive: RESET-EARLY re-derivation kinetics; RESET-ALL full
profile; NAT profile vs P5o anchors.

## Scope limits (declared)

Single model/material; reset destroys answer computation (ratio is the
primary metric, flip descriptive); the kernel is derived from natural
attention, so a context-free query may distort obs/pred jointly
(ratio is within-row normalized, but idiosyncratic embedding-query
attention can shift it either way — hence the MIXED-STATE band).
