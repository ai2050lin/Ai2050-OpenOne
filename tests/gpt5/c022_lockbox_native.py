"""Frozen native readout and discovery-only calibration for the C022 v3 proposal.

The caller must validate the separate approval, register the run, and pass the
exact frozen token inputs before invoking native_fields. Importing this file
does not initialize a model, GPU, or network connection.
"""

from hashlib import sha256
import time

import numpy as np

from deploy.fleet_checker import spearman, validate_program


TARGET_UNIT = 5605
N_MATCHED = 8
SEED = 20261129
DISCOVERY_RHO = .30
MIN_SCORE = .70
MARGIN = .05
DISCOVERY_COUNTS = {"goodfire": 20, "colour-memory": 10}


def native_fields(engine, token_rows, *, lane, goodfire_units=None, progress=None):
    """Read B20/B39 at the true last prompt token using the native streamed engine."""
    if lane not in DISCOVERY_COUNTS:
        raise ValueError("unknown C022 lane")
    torch = engine.t
    if not 1 <= len(token_rows) <= 8 or any(not 1 <= len(ids) <= 80 for ids in token_rows):
        raise ValueError("frozen capture layout requires 1–8 prompts of at most 80 tokens")
    pads = [80 - len(ids) for ids in token_rows]
    with torch.inference_mode():
        ids = torch.as_tensor([[engine.tok.pad_token_id] * pad + ids
                               for pad, ids in zip(pads, token_rows, strict=True)], device="cuda")
        ix = torch.arange(80, device="cuda")
        valid = ix[None, :] >= torch.as_tensor(pads, device="cuda")[:, None]
        mask = valid[:, None, None, :] & (ix[None, :] <= ix[:, None])[None, None]
        positions = (valid.cumsum(-1) - 1).masked_fill(~valid, 1)
        x = engine.decoder.embed_tokens(ids)
        started = time.monotonic()
        for index in range(40):
            with engine.block(index) as block:
                q, k, v = engine.qkv(block, x, engine.rope(x, positions))
                attention = engine.attention(block, q, k, v, mask)
                captured = []
                if lane == "goodfire" and index == 39:
                    def retain(_module, incoming):
                        middle = incoming[0][:, -1]
                        if goodfire_units is not None:
                            middle = middle[:, goodfire_units]
                        if middle.dtype != torch.bfloat16:
                            raise ValueError("B39 activation is not native BF16")
                        captured.append(middle.detach().contiguous().view(torch.uint16).cpu().numpy().copy())

                    hook = block.mlp.down_proj.register_forward_pre_hook(retain)
                    try:
                        x = engine.residual(block, x, attention)
                    finally:
                        hook.remove()
                    goodfire, = captured
                else:
                    x = engine.residual(block, x, attention)
                if index == 20:
                    last20 = x[:, -1].detach().contiguous()
                    if last20.dtype != torch.bfloat16:
                        raise ValueError("B20 residual is not native BF16")
                    rms = last20.float().square().mean(-1).sqrt().cpu().numpy()
                    residual = last20.view(torch.uint16).cpu().numpy().copy()
            if progress and index in (0, 9, 19, 29, 39):
                progress(f"lockbox {lane}", index + 1, 40, started, engine)
        result = {"b20_rms": rms, "b20_last_residual_bf16": residual}
        if lane == "goodfire":
            return result | {"b39_activation_bf16": goodfire}
        logits = engine.logits(x[:, -1])
        if logits.dtype != torch.bfloat16:
            raise ValueError("colour logits are not native BF16")
        return result | {"first_logits_bf16": logits.contiguous().view(torch.uint16).cpu().numpy().copy()}


def colour_target(logits, accepted, palette):
    """Score the native first-step logits without incorporating reference labels into the prompt."""
    ids = {i for colour, choices in palette.items() if colour in accepted for i in choices}
    other = {i for colour, choices in palette.items() if colour not in accepted for i in choices}
    if not ids or not other or ids & other or not np.isfinite(logits).all():
        raise ValueError("incomplete colour token partition or non-finite vocabulary")
    margin = float(max(logits[i] for i in ids)) - float(max(logits[i] for i in other))
    first = int(np.argmax(logits))
    return {"truth": margin, "colour_correct": margin > 0, "top_token_id": first,
            "global_top1_accepted": first in ids,
            "global_top1_outside_palette": first not in ids and first not in other,
            "vocabulary_top_tie_count": int(np.count_nonzero(logits == logits[first]))}


def score_calibration_on_lockbox(lane, truth, predictor, baselines):
    """Evaluate the frozen lockbox gates locally before checking server readback."""
    expected = {"constant", "token_length", "text_position"}
    if lane == "goodfire":
        expected.update(f"matched_{j + 1:02d}" for j in range(N_MATCHED))
    y = np.asarray(truth, dtype=np.float64)
    if (lane not in DISCOVERY_COUNTS or set(baselines) != expected or y.shape != (48,)
            or not np.isfinite(y).all() or len(np.unique(y)) < 4):
        raise ValueError("incomplete or degenerate independent lockbox data")
    scores = {}
    for name, values in {**baselines, "program": predictor}.items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (48,) or not np.isfinite(values).all():
            raise ValueError("one finite frozen prediction per locked case is required")
        score = spearman(values, y)
        if score is None and name not in ("constant", "program"):
            raise ValueError("frozen lockbox comparator has degenerate ranks")
        scores[name] = 0. if score is None and name == "constant" else score
    rho = scores.pop("program")
    threshold = max(MIN_SCORE, max(scores.values()) + MARGIN)
    correct = int(np.count_nonzero(y > 0)) if lane == "colour-memory" else None
    return {"spearman": rho, "threshold": threshold, "baselines": scores, "n": 48,
            "prediction_gate_passed": rho is not None and rho >= threshold,
            "behaviour_gate_passed": correct >= 29 if correct is not None else None,
            "colour_correct": correct}


def ridge(x, y):
    mu = x.mean(0)
    sigma = x.std(0)
    sigma = np.where(sigma > 0, sigma, 1.)
    # alpha=1 on the training fold in standardized units; intercept unpenalized.
    z = (x - mu) / sigma
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean())) / sigma
    return w, float(y.mean() - mu @ w)


def matched_units(raw, fold_id):
    frequency = np.mean(np.abs(raw) >= 1., axis=0)
    magnitude = np.sqrt(np.mean(np.square(raw), axis=0))
    target = magnitude[TARGET_UNIT]
    if not np.isfinite(target) or target <= 0:
        raise ValueError("B39 target RMS is degenerate on the discovery fold")
    eligible = np.flatnonzero(
        (np.abs(frequency - frequency[TARGET_UNIT]) <= .10)
        & (magnitude >= .8 * target) & (magnitude <= 1.25 * target)
    )
    candidates = (int(i) for i in eligible if i != TARGET_UNIT)
    selected = sorted(candidates, key=lambda i: sha256(f"{SEED}:{fold_id}:{i}".encode()).digest())[:N_MATCHED]
    if len(selected) != N_MATCHED:
        raise ValueError("fewer than eight activity/RMS-matched control units in discovery")
    return selected


def calibrate(lane, case_ids, truth, allowed_x, text_x, raw_goodfire=None):
    """Fit A-stage only, leave one genus out; return frozen coefficients if the gate passes."""
    y = np.asarray(truth, dtype=np.float64)
    x = np.asarray(allowed_x, dtype=np.float64)  # token length, B20 last-position RMS
    text = np.asarray(text_x, dtype=np.float64)  # length, genus letters, epithet letters
    n = len(case_ids)
    if not (n == DISCOVERY_COUNTS.get(lane) and len(set(case_ids)) == n
            and x.shape == (n, 2) and text.shape == (n, 3) and y.shape == (n,)
            and all(np.isfinite(a).all() for a in (x, text, y)) and len(np.unique(y)) >= 4):
        raise ValueError("incomplete or degenerate independent discovery data")
    activity = None
    if lane == "goodfire":
        activity = np.asarray(raw_goodfire, dtype=np.float64)
        if activity.shape != (n, 17408) or not np.isfinite(activity).all():
            raise ValueError("matched-unit calibration requires all native B39 unit values")
        if not np.array_equal(activity[:, TARGET_UNIT], y):
            raise ValueError("discovery target does not match the frozen B39 coordinate")
    chosen = np.empty(n)
    text_only = np.empty(n)
    token_only = np.empty(n)
    controls = np.empty((n, N_MATCHED)) if activity is not None else None
    for i, case_id in enumerate(case_ids):
        mask = np.arange(n) != i
        for predictors, scores in ((x, chosen), (text, text_only), (x[:, :1], token_only)):
            w, b = ridge(predictors[mask], y[mask])
            scores[i] = predictors[i] @ w + b
        if activity is not None:
            units = matched_units(activity[mask], case_id)
            for j, unit in enumerate(units):
                one = activity[:, unit:unit + 1]
                w, b = ridge(one[mask], y[mask])
                controls[i, j] = one[i] @ w + b
    scores = {"constant": 0., "token_length": spearman(token_only, y), "text_position": spearman(text_only, y)}
    if controls is not None:
        scores.update({f"matched_{j + 1:02d}": spearman(controls[:, j], y) for j in range(N_MATCHED)})
    score = spearman(chosen, y)
    if score is None or any(s is None for s in scores.values()):
        raise ValueError("at least one frozen discovery predictor has degenerate ranks")
    passed = score >= max(DISCOVERY_RHO, max(scores.values()) + MARGIN)
    if lane == "colour-memory":
        passed = passed and int(np.count_nonzero(y > 0)) / n >= .60
    if not passed:
        return {"discovery_gate_passed": False, "score": score, "baselines": scores}
    w, b = ridge(x, y)
    program = {"kind": "linear", "bias": b,
               "weights": {"token_length": float(w[0]), "b20_last_input_rms": float(w[1])}}
    validate_program(program, {"feature_sources": program["weights"]})
    coefficients = {}
    for name, predictors in (("text_position", text), ("token_length", x[:, :1])):
        bw, bb = ridge(predictors, y)
        coefficients[name] = {"weights": bw.tolist(), "bias": bb}
    units = matched_units(activity, "all-discovery") if activity is not None else []
    for j, unit in enumerate(units):
        bw, bb = ridge(activity[:, unit:unit + 1], y)
        coefficients[f"matched_{j + 1:02d}"] = {"unit": unit, "weights": bw.tolist(), "bias": bb}
    return {"discovery_gate_passed": True, "score": score, "baselines": scores,
            "program": program, "baseline_coefficients": coefficients, "matched_units": units,
            "constant_prediction": float(y.mean())}
