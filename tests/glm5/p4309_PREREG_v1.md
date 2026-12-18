# P4309 PREREG v1 - blind prediction (4): linear transform test [zero GPU]
Frozen 2026-12-16 12:37. Input: tests/glm5/result/p4307_kdir_unemb/
report_main.json (full-layer cos_mean curves, frozen).
Rule: per model, per word: peak = max cos over layers BEFORE late band
(glm/qwen L0-29, gemma L0-23). Linear-support branch requires peak >= 0.3
AND peak > model rand_q95 AND (peak - late_med) > 0.1 (a real mid-layer
alignment, not monotone growth). Otherwise -> NONLINEAR_OR_DISTRIBUTED.
Joint: >=2 models with >=2 words linear-support -> TRANSFORM_LINEAR_SUPPORTED;
all models zero words -> TRANSFORM_NONLINEAR_CONFIRMED; else TRANSFORM_MIXED.
