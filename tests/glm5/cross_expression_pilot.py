"""Prepare and collect the registered Phase 3091 Qwen3-14B pilot."""

from __future__ import annotations

import json
import os
import subprocess
from itertools import batched
from pathlib import Path
import sys
import time

# The routine runner executes the archived copy rather than the checkout file.
ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "deploy/storage_policy.json").is_file() and (p / "tests/glm5").is_dir())
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]

from cross_expression_material import FRAMES, REGIONS, SEED, pilot_rows, validate
from deploy.storage_policy import check_write, checked_dir, staging_file
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan
from tools.power_analysis import check_phase

MODEL = ROOT / "models/hf/Qwen3-14B"
OUTPUT = ROOT / "tests/glm5/result/cross_expression_14b_v1"
SNAPSHOT = "1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce"
HEADS = {26: (36, 7), 30: (18, 25, 3, 33)}
BATCH = 8
SHARD = 128
PILOT_MIN = 0.75
PEAK_GIB = 3


def source_hashes():
    from paradigm_routes import sources

    # Include the known streaming engine and its source chain from the existing runner.
    paths = ("cross_expression_pilot.py", "cross_expression_material.py", "kv_length_shape.py",
             "kv_bf_q14.py", "source_binding_resources.py")
    return sources() | {f"tests/glm5/{p}": file_sha(ROOT / "tests/glm5" / p) for p in paths}


def prepare():
    from transformers import AutoTokenizer
    from shared.dist_protocol.natural_register_runner import snapshot

    out = checked_dir(OUTPUT, PEAK_GIB * 2**30, operation="跨表达试跑材料")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = pilot_rows(tokenizer)
    print(f"Tokenizer, paired targets and causal spans checked for {len(rows)} views", flush=True)
    current = snapshot(MODEL)
    if current != SNAPSHOT:
        raise ValueError(f"weight/tokenizer snapshot differs from historical Qwen3-14B: {current}")
    tok_files = {p.name: file_sha(p) for p in sorted(MODEL.glob("*token*")) if p.is_file()}
    if "tokenizer.json" not in tok_files:
        raise ValueError("tokenizer.json is missing")
    code = source_hashes()
    scoring = digest({"paired_min": PILOT_MIN, "score": "logsumexp of token variants",
                      "head_basis_check": "p95 relative L2 <= .015"})
    run_script = file_sha(Path(__file__))
    questions = out / "pilot-questions.jsonl"
    with staging_file(questions) as staged, staged.open("wb") as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")
    questions_sha = file_sha(questions)
    n = 2048
    power = check_phase(.03, n, .10, .05 / 4)
    if not power["pass"]:
        raise ValueError("proposed paired confirmation pool is underpowered")
    plan = {
        "schema": "research_test_plan.v1", "kind": "real",
        "title": "Qwen3-14B multilingual, style, temporal-source and syntax pilot",
        "objective": "Calibrate valid behavior and source-specific attention measurements for Phase 3091.",
        "principle": "Change target timestamps without moving records; vary framed language, record presentation and syntax.",
        "hypothesis": "Swapping timestamps changes the chosen box across styles and frames; region reads and writes can be measured.",
        "alternatives": "Physical row order, box prior, named token copying and text-length changes. Python presents records; answer remains symbolic.",
        "criteria": "Each language/style/query syntax/frame stratum requires at least 75% paired margin-direction and both-correct rates. "
                    "Selected-head replay P95 normalized L2 error <= .015. Pilot is engineering and behavior calibration.",
        "domains": ["KN", "RS", "GR"],
        "family_ids": ["phase3091.cross-expression", "temporal-binding", "record-lookup"],
        "dataset": {
            "id": "cross-expression-14b-pilot", "revision": "1",
            "content_sha256": questions_sha, "questions_file_sha256": questions_sha,
            "case_count": len(rows), "exposure": "author-composed pilot; development use only",
            "split_manifest_sha256": digest([(r["case_id"], r["family"], r["frame"]) for r in rows]),
        },
        "acquisition": {
            "model_id": "Qwen3-14B", "model_snapshot": current,
            "tokenizer_sha256": digest(tok_files), "inputs_sha256": digest([r["token"]["ids"] for r in rows]),
            "code_sha256": digest(code), "environment_sha256": digest(runtime_identity()),
            "precision": "original BF16 with FP32 attention diagnostics", "seed": SEED,
            "entrypoint_sha256": run_script, "questions_file_sha256": questions_sha,
            "generation": {"script_args": ["collect"], "steps": 1, "thinking": False,
                           "attention": "native Qwen SDPA", "pad": "right at fixed pilot width", "batch": BATCH},
            "capture": {"layers": "all", "readouts": ["answer_marker_final_token"],
                        "boundary": "block input and final pre-norm residual; per-region selected writes; full logits",
                        "targets": [f"B{block}/H{head}" for block, heads in HEADS.items() for head in heads]},
        },
        "analysis": {
            "method_version": "cross-expression-pilot.v1", "code_sha256": digest(code),
            "scoring_sha256": scoring,
            "selection": {"split": "pilot", "frames": FRAMES, "existing_heads": HEADS,
                          "regions": REGIONS, "heldout_access": "none", "source_files": code,
                          "reuse_rationale": "Use old B26/H36 and B30 as fixed comparators; old data omit this timestamp/voice panel."},
            "required_artifact_roles": ["questions", "protocol", "case_results", "results", "native_field"],
        },
        "entrypoint_sha256": run_script, "execution_args": ["collect"],
    }
    validate_plan(plan)
    save(out / "pilot-plan.json", plan)
    save(out / "material-check.json", {
        "state": "material_validated_no_model_forward", "views": len(rows),
        "families": len({r["family"] for r in rows}), "frames": FRAMES,
        "token_lengths": [min(len(r["token"]["ids"]) for r in rows), max(len(r["token"]["ids"]) for r in rows)],
        "common_query_token": rows[0]["token"]["ids"][-1],
        "questions_sha256": questions_sha, "plan_sha256": digest(plan),
        "confirmation_budget_example": power,
        "confirmation_budget_note": "Four binary family-paired primary comparisons at Bonferroni alpha .0125; "
                                    "continuous scores and linguistic subgroups need their own budget.",
    })
    print(f"Pilot plan and actual tokenized inputs saved to {out}", flush=True)


def measure_regions(model, layer, block, panel, q, k, v, untouched, mask):
    t = model.t
    batch = t.arange(len(q), device=q.device)
    end = panel["c"].to(q.device)
    alpha = model.read(q[batch, :, end].unsqueeze(2), k, mask[batch, :, end].unsqueeze(2))
    groups = panel["regions"].to(q.device)
    masses = t.einsum("bht,brt->bhr", alpha, groups)
    if not t.allclose(masses.sum(-1), t.ones_like(masses[..., 0]), rtol=0, atol=5e-6):
        raise ValueError("source masses do not sum to one at the causal query")
    panel["mass"].append(masses.cpu().numpy())
    for head in HEADS.get(block, ()):
        weighted = alpha[:, head, None] * groups
        raw = weighted @ v[:, head // model.groups].float()
        ref = untouched[batch, end, head].float()
        error = (raw.sum(1) - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)
        width = raw.shape[-1]
        projection = layer.self_attn.o_proj.weight[:, head * width:(head + 1) * width].float()
        panel["write"].append((raw @ projection.T).cpu().numpy())
        panel["replay_error"].append(error.cpu().numpy())


def run_shard(model, rows, width, offset, total, start):
    import numpy as np
    from kv_length_shape import packet
    from source_binding_resources import resources

    t = model.t
    panels = []
    for batch_rows in batched(rows, BATCH):
        panel = packet(model, batch_rows, width)
        spans = t.zeros((len(batch_rows), len(REGIONS), width), dtype=t.float32)
        for i, row in enumerate(batch_rows):
            for r, name in enumerate(REGIONS):
                spans[i, r, row["regions"][name]] = 1
        panel.update(regions=spans, field=[], mass=[], write=[], replay_error=[])
        panels.append(panel)
    for i in range(len(model.layers)):
        if i % 5 == 0:
            done = offset + i
            elapsed = time.monotonic() - start
            print(json.dumps({"stage": "native_stream", "done_layers": done, "total_layers": total,
                              "elapsed_s": round(elapsed, 1), "eta_s": round(elapsed * (total - done) / done, 1) if done else None,
                              "cuda_allocated_bytes": t.cuda.memory_allocated(), **resources()}), flush=True)
        with model.block(i) as layer:
            for panel in panels:
                x, mask = panel["x"].cuda(), panel["mask"].cuda()
                batch = t.arange(len(x), device=x.device)
                end = panel["c"].cuda()
                panel["field"].append(x[batch, end].contiguous().view(t.uint16).cpu().numpy())
                q, k, v = model.qkv(layer, x, [a.cuda() for a in panel["angles"]])
                heads = model.attention(layer, q, k, v, mask)
                measure_regions(model, layer, i, panel, q, k, v, heads, mask)
                panel["x"] = model.residual(layer, x, heads).cpu()
    logits = []
    for panel in panels:
        end = panel["x"][t.arange(len(panel["c"])), panel["c"]].cuda()
        panel["field"].append(end.contiguous().view(t.uint16).cpu().numpy())
        logits.append(model.logits(end).float().cpu().numpy())
    return {key: np.concatenate([np.stack(p[key], axis=1) for p in panels])
            for key in ("field", "mass", "write", "replay_error")} | {"logits": np.concatenate(logits)}


def score(rows, logits, tokenizer):
    import numpy as np

    for row, values in zip(rows, logits, strict=True):
        a, b = (float(np.logaddexp.reduce(values[row["choices"][label]])) for label in "AB")
        top = int(values.argmax())
        output = {"top_token_id": top, "text": tokenizer.decode([top]), "margin_A_minus_B": a - b,
                  "forced_correct": (a > b if row["gold"] == "A" else b > a),
                  "top1_correct": top in row["choices"][row["gold"]]}
        yield {**row, "output": output}


def pilot_gate(results):
    from collections import defaultdict

    strata = defaultdict(list)
    by_cell = {(r["family"], *r["factors"]): r for r in results}
    for row in results:
        language, style, swap, voice = row["factors"]
        if swap:
            continue
        paired = by_cell[row["family"], language, style, 1, voice]
        sign = 1 if row["gold"] == "A" else -1
        direction = sign * (row["output"]["margin_A_minus_B"] - paired["output"]["margin_A_minus_B"]) > 0
        both = row["output"]["forced_correct"] and paired["output"]["forced_correct"]
        strata[(row["frame"], language, style, voice)].append((direction, both))
    if len(strata) != 24 or any(len(pairs) != 16 for pairs in strata.values()):
        raise ValueError("incomplete pilot strata")
    return [{"stratum": list(key), "n": len(pairs),
             "paired_direction_rate": sum(p[0] for p in pairs) / len(pairs),
             "both_forced_correct_rate": sum(p[1] for p in pairs) / len(pairs),
             "passed": all(sum(metric) / len(pairs) >= PILOT_MIN for metric in zip(*pairs, strict=True))}
            for key, pairs in sorted(strata.items())]


def collect():
    if not {"AI2050_TEST_WORK_DIR", "AI2050_TEST_QUESTIONS"} <= os.environ.keys():
        raise SystemExit("Use the registered run_routine_test.py entry point")
    import math
    import numpy as np
    import torch
    from kv_natural_run import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    out = Path(os.environ["AI2050_TEST_WORK_DIR"])
    rows = [json.loads(line) for line in Path(os.environ["AI2050_TEST_QUESTIONS"]).read_bytes().splitlines()]
    validate(rows)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print("Checking original Qwen3-14B files against registered snapshot", flush=True)
    if snapshot(MODEL) != SNAPSHOT:
        raise ValueError("Qwen3-14B snapshot changed")
    width = max(len(r["token"]["ids"]) for r in rows)
    artifacts = []
    results, errors = [], []
    start = time.monotonic()
    print(f"Loading original BF16 Qwen3-14B, {len(rows)} pilot views, width {width}", flush=True)
    with GpuLease(), torch.inference_mode():
        torch.manual_seed(SEED)
        torch.set_num_threads(4)
        model = Engine()
        try:
            total = len(model.layers) * math.ceil(len(rows) / SHARD)
            with (out / "case_results.jsonl").open("wb") as records:
                for number, group in enumerate(batched(rows, SHARD)):
                    arrays = run_shard(model, group, width, number * len(model.layers), total, start)
                    arrays["case_ids"] = np.array([r["case_id"] for r in group])
                    path = check_write(out / f"pilot-native-{number:03}.npz", sum(a.nbytes for a in arrays.values()) + 2**20,
                                       operation="保存注意力与原生坐标")
                    with staging_file(path) as staged, staged.open("wb") as stream:
                        np.savez(stream, **arrays)
                    errors.extend(arrays["replay_error"].tolist())
                    artifacts.append({"path": path.name, "role": "native_field", "retention": "important"})
                    save(out / "artifacts.json", {"schema": "research_test_files.v1", "files": artifacts})
                    scored = list(score(group, arrays["logits"], model.tok))
                    for row in scored:
                        records.write(canonical(row) + b"\n")
                    records.flush()
                    results.extend(scored)
                    print(f"Saved views {len(results)}/{len(rows)}", flush=True)
        finally:
            model.close()
    gates = pilot_gate(results)
    replay_p95 = float(np.quantile(errors, .95))
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    changed = subprocess.check_output([*git, "status", "--porcelain"], cwd=ROOT, text=True)
    provenance = {"git_sha": revision, "git_dirty": bool(changed), "model_path": str(MODEL),
                  "model_revision": SNAPSHOT, "seed": SEED}
    save(out / "conclusion.json", {"provenance": provenance,
                                    "objective": "behavior and native measurement calibration",
                                    "views": len(results), "strata": gates, "replay_error_p95": replay_p95,
                                    "technical_gate": replay_p95 <= .015,
                                    "behavior_gate": all(row["passed"] for row in gates),
                                    "scientific_confirmation": "pending independent discovery and holdout"})


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        collect()
    else:
        raise SystemExit("Expected prepare or collect")
