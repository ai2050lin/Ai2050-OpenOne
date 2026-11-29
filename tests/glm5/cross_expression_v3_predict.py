"""Frozen prediction from text and L20 coordinates to late source, write, and logits."""

from collections import defaultdict
import hashlib
from itertools import batched
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "deploy/storage_policy.json").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]

import numpy as np
import cross_expression_v3 as previous
from cross_expression_v3_material import HOLDOUT_FRAMES, LEVELS, PILOT_FRAMES, REGIONS, encode, events
from deploy.storage_policy import checked_dir, check_write, staging_file
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan
from tools.power_analysis import check_phase

OUT = ROOT / "tests/glm5/result/cross_expression_14b_v3_holdout"
SEED = 30942028
DISCOVERY, CONFIRM = 96, 640
TEXT_WIDTH, NATIVE_WIDTH, EARLY, RIDGE = 192, 96, 20, 8.
ARMS = ("text", "text_random_native", "text_selected_native")
SHARD = 192


def rewrite_heldout(tok, row):
    before = row["prompt"]
    encoding = tok(before, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoding.offset_mapping
    q = row["regions"]["query"]
    left = before.rfind("\n", 0, offsets[q[0]][1]) + 1
    right = before.index("\n", offsets[q[0]][1])
    name = row["names"][0]
    if row["language"] == "en":
        rule = "bearing the CURRENT tag" if row["cue"] == "label" else "bearing the higher time number"
        new = (f"Filter the rows to parcel {name}. Report the color of the container in its row {rule}."
               if row["frame"] == "dispatch" else
               f"Identify the box for {name} by examining its two entries. The relevant entry is the one {rule}.")
    else:
        rule = "带 CURRENT 标签" if row["cue"] == "label" else "带较大时间数字"
        new = (f"调度时先筛出包裹{name}的两行，再取其中{rule}的一行。读出该行的箱色。"
               if row["frame"] == "dispatch" else f"巡检包裹{name}时，找到它自己的两行。以{rule}的一行为准，确定箱子的颜色。")
    prompt = before[:left] + new + before[right:]
    delta = len(new) - (right - left)
    spans = {}
    for region, positions in row["regions"].items():
        if region == "other" or not positions:
            continue
        a, b = offsets[positions[0]][0], offsets[positions[-1]][1]
        spans[region] = (left if region == "query" else a + (delta if a >= right else 0),
                         b + (delta if b >= right else 0))
    after = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    new_ids = after.input_ids
    if before.splitlines()[0] != prompt.splitlines()[0] or after.input_ids[-1] != row["token"]["ids"][-1]:
        raise ValueError("heldout rewrite changed the chat or query endpoint")
    suffix = tok.encode(prompt + row["gold"], add_special_tokens=False)
    if suffix[:-1] != new_ids or suffix[-1] not in row["choices"][row["gold"]]:
        raise ValueError("heldout rewrite changed answer tokenization")
    region_positions = {key: [] for key in REGIONS}
    for i, (a, b) in enumerate(after.offset_mapping):
        while a < b and prompt[a].isspace():
            a += 1
        label = next((key for key, (x, y) in spans.items() if a < b and x <= a < y), "other")
        region_positions[label].append(i)
    if not all(region_positions[f"record_{j}"] for j in range(4)):
        raise ValueError("missing record span after rewrite")
    return row | {"prompt": prompt, "token": {"ids": new_ids, "slots": [len(new_ids) - 1]}, "regions": region_positions}


def prepare():
    from transformers import AutoTokenizer

    pilot = json.loads((previous.OUT / "conclusion.json").read_bytes())
    if not pilot["technical_gate"] or not pilot["staged_eligible_cues"]:
        raise ValueError("pilot has no eligible staged cue")
    scopes = [(cue, mode) for cue in LEVELS if cue in pilot["staged_eligible_cues"]
              for mode in (("color", "given", "direct") if cue in pilot["joint_eligible_cues"] else ("color", "given"))]
    n_scopes = len(scopes)
    maximum = math.ceil((DISCOVERY + CONFIRM) * n_scopes * 2 * 1.6e6 * 1.2 / (2**30)) + 2
    checked_dir(OUT, maximum * 2**30)
    material = previous.OUT / "pilot-questions.jsonl"
    exclusions = previous.prior_names() | {name for line in material.read_bytes().splitlines()
                                           for name in json.loads(line)["names"]}
    tok = AutoTokenizer.from_pretrained(previous.existing.MODEL, local_files_only=True)
    pool = iter(events((DISCOVERY + CONFIRM) * n_scopes, exclusions, first=1000))
    rows = []
    for split, count, frames in (("discovery", DISCOVERY, PILOT_FRAMES), ("confirm", CONFIRM, HOLDOUT_FRAMES)):
        for scope, (cue, mode) in enumerate(scopes):
            for i in range(count):
                event = next(pool)
                frame = frames[(i // 4) % 2]
                # New family in each mode/cue. Retain both views of the paired factor.
                conditions = ((i % 2, 0), (i % 2, 1)) if mode == "given" else ((0, (i // 2) % 2), (1, (i // 2) % 2))
                for swap, remap in conditions:
                    row = encode(tok, event, cue, swap, mode, remap if mode != "color" else 0, frame)
                    if split == "confirm":
                        row = rewrite_heldout(tok, row)
                    rows.append(row | {"edit": "", "split": split, "scope": scope})
    power = check_phase(.05, CONFIRM, .10, .05 / 3)
    power["expected_delta_pt"] = 5
    expected_cont = NormalDist().cdf(.15 * math.sqrt(CONFIRM) - NormalDist().inv_cdf(1 - .05 / 6))
    if not power["pass"] or expected_cont < .8:
        raise ValueError("too few independent confirmation families")
    path = OUT / "pilot-questions.jsonl"
    with staging_file(path) as tmp, tmp.open("wb") as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")
    source = previous.source_files() | {"tests/glm5/cross_expression_v3_predict.py": file_sha(Path(__file__))}
    code_sha, qhash = digest(source), file_sha(path)
    plan = json.loads((previous.OUT / "pilot-plan.json").read_bytes())
    plan.update(title="Qwen3-14B box plus code: freeze predictors and confirm on independent events and frames",
                objective="Forecast internal source rankings, projected source writes, and next-token distributions from a previous layer on wholly unseen events and two withheld prompt frames.",
                principle="Text position and hashed ngrams compete with equal-width native-coordinate predictors that only read L20. Freeze ridge weights and feature indices on discovery.",
                alternatives="Lexical and position shortcuts, task and frame shifts, diffuse computation, low variance or a classifier that recovers the expected answer but fails to predict the model distribution.",
                hypothesis="Text plus selected native L20 coordinates predicts the untouched later candidate trace better than text-only and equal-budget random coordinates.",
                criteria="Per eligible cue and readout, require paired absolute >=.75 natural behavior in each of two heldout frames. On identical cases score top four-record source agreement (or top seven source regions for mapping), native write squared error, and full-vocabulary KL. Selected versus stronger text/random baseline must improve family-mean squared error and KL by >=5%, and source-choice accuracy by >=5 percentage points. Require a positive family bootstrap lower bound at corrected alpha .05/3 for each and no frame reversal. Reconstruction P95 <=.015.")
    plan["dataset"] = {"id": "cross-expression-box-code-holdout", "revision": "1", "case_count": len(rows),
                       "content_sha256": qhash, "questions_file_sha256": qhash,
                       "split_manifest_sha256": digest([(r["family"], r["split"], r["frame"], r["scope"]) for r in rows]),
                       "exposure": "new independent events; confirmation has two newer sentence frames"}
    from deploy.test_archive_client import runtime_identity
    plan["acquisition"].update(inputs_sha256=digest([r["token"]["ids"] for r in rows]), code_sha256=code_sha,
                               entrypoint_sha256=file_sha(Path(__file__)), questions_file_sha256=qhash, seed=SEED,
                               environment_sha256=digest(runtime_identity()), generation=plan["acquisition"]["generation"] | {"script_args": ["collect"]})
    plan["acquisition"]["capture"]["boundary"] = "all layer residuals and regional attention, fixed writes, full original logits"
    plan["analysis"] = {"method_version": "cross-expression-v3.holdout-v1", "code_sha256": code_sha,
                        "scoring_sha256": digest([ARMS, EARLY, RIDGE, TEXT_WIDTH, NATIVE_WIDTH]),
                        "selection": {"scopes": scopes, "discovery_per_scope": DISCOVERY, "confirm_per_scope": CONFIRM,
                                      "source_files": source, "storage_gib": maximum, "paired_power": power,
                                      "continuous_standardized_effect": .15, "continuous_power": round(expected_cont, 3),
                                      "predictor_boundary": "L20 and same prefix text only"},
                        "required_artifact_roles": ["questions", "protocol", "case_results", "results", "native_field", "derived"]}
    plan["entrypoint_sha256"] = file_sha(Path(__file__))
    validate_plan(plan)
    save(OUT / "pilot-plan.json", plan)
    print(f"{len(rows)} views, {len(rows)//2} events, plan {digest(plan)}", flush=True)


def text_features(rows):
    matrix = np.zeros((len(rows), TEXT_WIDTH), dtype=np.float32)
    for i, row in enumerate(rows):
        ids = row["token"]["ids"]
        fields = [f"length:{len(ids)//16}", f"lang:{row['language']}", f"style:{row['style']}"]
        fields += [f"{region}:{positions[0]//4}:{len(positions)}" for region, positions in row["regions"].items() if positions]
        fields += [repr(tuple(ids[j:j+n])) for n in (1, 2, 3) for j in range(len(ids)-n+1)]
        for item in fields:
            key = int.from_bytes(hashlib.blake2s(item.encode(), digest_size=4).digest())
            matrix[i, (key >> 1) % TEXT_WIDTH] += 1 if key & 1 else -1
    return matrix


def decode(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def targets(rows, raw):
    if rows[0]["mode"] == "given":
        # Use both declared mapping heads, with the two legend writes added in residual space.
        routing = raw["mass"][:, 30, [18, 25], :7].mean(axis=1)
        write = raw["write"][:, 1:, REGIONS.index("legend")].sum(axis=1)
    else:
        routing = raw["mass"][:, 26, 36, :4]
        index = np.arange(len(rows))
        target = np.array([r["target_source"] for r in rows])
        rival = np.array([r["rival"] for r in rows])
        write = raw["write"][index, 0, target] - raw["write"][index, 0, rival]
    return routing, write, decode(raw["field"][:, -1])


def fit(x, y):
    mean = x.mean(0)
    scale = x.std(0).clip(.001)
    z = (x - mean) / scale
    avg = y.mean(0)
    weight = np.linalg.solve(z.T @ z + np.eye(z.shape[1], dtype=np.float32) * RIDGE, z.T @ (y - avg))
    return mean, scale, avg, weight


def predict(x, fit_result):
    mean, scale, avg, weight = fit_result
    return ((x - mean) / scale) @ weight + avg


def score_predictions(model, rows, data, frozen):
    t = model.t
    a, w, h = targets(rows, data)
    text = text_features(rows)
    x = decode(data["field"][:, EARLY])
    n, d = a.shape[1], w.shape[1]
    source, writes, output = [], [], []
    logits = data["logits"]
    for features, coefficients in ((text, frozen[0]),
                                   (np.column_stack([text, x[:, frozen[3]]]), frozen[1]),
                                   (np.column_stack([text, x[:, frozen[4]]]), frozen[2])):
        guess = predict(features, coefficients)
        source.append(guess[:, :n].argmax(1) == a.argmax(1))
        writes.append(((guess[:, n:n+d] - w)**2).mean(1))
        kls = []
        for offset in range(0, len(guess), 24):
            actual = t.from_numpy(logits[offset:offset+24]).cuda().log_softmax(-1)
            v = t.from_numpy(guess[offset:offset+24, n+d:].copy()).cuda().to(t.bfloat16)
            proposed = model.logits(v).float().log_softmax(-1)
            kls.extend((actual.exp() * (actual - proposed)).sum(-1).cpu().tolist())
        output.append(kls)
    return np.stack((source, writes, output), axis=-1).transpose(1, 0, 2)


def freeze(discovery, scopes):
    fits, metadata = {}, {}
    for scope in range(len(scopes)):
        packs = discovery[scope]
        early = np.concatenate([p[0] for p in packs])
        text = np.concatenate([p[1] for p in packs])
        y = np.concatenate([p[2] for p in packs])
        rank = np.argsort(-early.var(axis=0), kind="stable")
        selected = rank[:NATIVE_WIDTH]
        random = np.random.default_rng(SEED + scope).choice(rank[NATIVE_WIDTH:], NATIVE_WIDTH, replace=False)
        frozen = (fit(text, y), fit(np.column_stack([text, early[:, random]]), y),
                  fit(np.column_stack([text, early[:, selected]]), y), random, selected)
        fits[scope] = frozen
        metadata[f"{scope}_random"], metadata[f"{scope}_selected"] = random, selected
        for arm, params in enumerate(frozen[:3]):
            for key, value in zip(("mean", "scale", "response", "weight"), params, strict=True):
                metadata[f"{scope}_{arm}_{key}"] = value
    return fits, metadata


def result_summary(results, scopes):
    confirmation = defaultdict(list)
    for row in results:
        if row["split"] == "confirm":
            confirmation[row["scope"]].append(row)
    rng = np.random.default_rng(SEED)
    summary = []
    for scope, rows in sorted(confirmation.items()):
        frame_data, pooled = {}, []
        for frame in HOLDOUT_FRAMES:
            panel = [r for r in rows if r["frame"] == frame]
            by_family = list(batched(panel, 2))
            if not all(len(p) == 2 and p[0]["family"] == p[1]["family"] for p in by_family):
                raise ValueError("mixed family")
            behavior = np.mean([all(r["output"]["correct"] for r in p) for p in by_family])
            arr = np.stack([np.mean([r["prediction"] for r in p], axis=0) for p in by_family])
            pooled.extend(arr)
            frame_data[frame] = {"families": len(arr), "behavior": float(behavior), "mean": arr.mean(0).tolist()}
        values = np.stack(pooled)
        means = values.mean(0)
        boot = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(1)
        gains = np.column_stack((boot[:, 2, 0] - boot[:, :2, 0].max(axis=1),
                                 boot[:, :2, 1].min(axis=1) - boot[:, 2, 1],
                                 boot[:, :2, 2].min(axis=1) - boot[:, 2, 2]))
        ci = np.quantile(gains, [.05 / 6, 1 - .05 / 6], axis=0)
        baselines = np.array([means[:2, 0].max(), means[:2, 1].min(), means[:2, 2].min()])
        differences = np.array([means[2, 0] - baselines[0], baselines[1] - means[2, 1], baselines[2] - means[2, 2]])
        stable = []
        for frame in frame_data.values():
            m = np.array(frame["mean"])
            stable.append((m[2, 0] >= m[:2, 0].max(), m[2, 1] <= m[:2, 1].min(), m[2, 2] <= m[:2, 2].min()))
        behavior = all(f["behavior"] >= .75 for f in frame_data.values())
        passed = (differences >= np.array([.05, .05 * baselines[1], .05 * baselines[2]])) & (ci[0] > 0) & np.all(stable, axis=0)
        summary.append({"scope": scopes[scope], "means": means.tolist(), "frames": frame_data,
                        "gains_ci_family": ci.tolist(), "behavior": behavior,
                        "passed": (passed & behavior).tolist()})
    return summary


def collect():
    import torch
    from kv_natural_run import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    out = Path(os.environ["AI2050_TEST_WORK_DIR"])
    path = Path(os.environ["AI2050_TEST_QUESTIONS"])
    plan = json.loads((path.parent / "protocol.json").read_bytes())
    scopes = plan["analysis"]["selection"]["scopes"]
    rows = [json.loads(l) for l in path.read_bytes().splitlines()]
    print("Checking separately registered heldout inputs and original snapshot", flush=True)
    current = previous.source_files() | {"tests/glm5/cross_expression_v3_predict.py": file_sha(Path(__file__))}
    if (file_sha(path) != plan["dataset"]["questions_file_sha256"] or current != plan["analysis"]["selection"]["source_files"]
            or snapshot(previous.existing.MODEL) != previous.existing.SNAPSHOT or not torch.cuda.is_available()):
        raise ValueError("changed frozen acquisition or unavailable CUDA")
    start = time.monotonic()
    width = max(len(r["token"]["ids"]) for r in rows)
    artifacts = []
    results, discovery, replay_errors = [], defaultdict(list), []
    shards = [(scope, split, part) for split in ("discovery", "confirm")
              for scope in range(len(scopes))
              for part in batched((r for r in rows if r["split"] == split and r["scope"] == scope), SHARD)]
    with GpuLease(), torch.inference_mode():
        torch.set_num_threads(4)
        model = Engine()
        try:
            frozen = None
            with (out / "case_results.jsonl").open("wb") as stream:
                for j, (scope, split, pack) in enumerate(shards):
                    if split == "confirm" and frozen is None:
                        frozen, meta = freeze(discovery, scopes)
                        target = check_write(out / "frozen-predictor.npz", sum(a.nbytes for a in meta.values()) + 2**20)
                        with staging_file(target) as temp, temp.open("wb") as f:
                            np.savez(f, **meta)
                        artifacts.append({"path": target.name, "role": "derived", "retention": "important"})
                        save(out / "predictor-freeze.json", {"sha256": file_sha(target),
                             "discovery_views": sum(len(p[0]) for packs in discovery.values() for p in packs),
                             "confirm_forward_started": False})
                        artifacts.append({"path": "predictor-freeze.json", "role": "derived", "retention": "important"})
                        print("Discovery predictor frozen before confirmation forward", flush=True)
                    data = previous.stream_shard(model, pack, width, j * len(model.layers), len(shards) * len(model.layers), start)
                    a, w, h = targets(pack, data)
                    replay_errors.extend(data["error"].ravel().tolist())
                    if split == "discovery":
                        discovery[scope].append((decode(data["field"][:, EARLY]), text_features(pack), np.column_stack([a, w, h])))
                    else:
                        data["prediction"] = score_predictions(model, pack, data, frozen[scope])
                    data["case_ids"] = np.array([r["case_id"] for r in pack])
                    target = check_write(out / f"holdout-native-{j:03d}.npz", sum(a.nbytes for a in data.values()) + 2**20)
                    with staging_file(target) as temp, temp.open("wb") as f:
                        np.savez(f, **data)
                    artifacts.append({"path": target.name, "role": "native_field", "retention": "important"})
                    save(out / "artifacts.json", {"schema": "research_test_files.v1", "files": artifacts})
                    for i, row in enumerate(previous.score(pack, data, model.tok)):
                        if split == "confirm":
                            row["prediction"] = data["prediction"][i].tolist()
                        stream.write(canonical(row) + b"\n")
                        results.append(row)
                    stream.flush()
                    print(f"Saved {len(results)}/{len(rows)}", flush=True)
        finally:
            model.close()
    p95 = float(np.quantile(replay_errors, .95))
    report = {"provenance": previous.identity() | {"seed": SEED}, "views": len(results), "arms": ARMS,
              "metric_order": ["source_match", "write_mse", "full_vocab_KL"],
              "reconstruction_p95": p95, "technical_gate": p95 <= .015,
              "results": result_summary(results, scopes)}
    save(out / "conclusion.json", report)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        collect()
    else:
        raise SystemExit("Expected prepare or collect")
