"""Qwen3-14B localization pilot with separate physical and symbolic readouts."""

from collections import defaultdict
from itertools import batched
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "deploy/storage_policy.json").is_file())
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]

import numpy as np
import cross_expression_pilot as existing
from cross_expression_v3_material import FAMILIES, LEVELS, REGIONS, SEED, pilot
from deploy.storage_policy import checked_dir, check_write, staging_file
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan
from tools.power_analysis import check_phase

OUT = ROOT / "tests/glm5/result/cross_expression_14b_v3"
HEADS = {26: (36,), 30: (18, 25)}
ARMS = ("sham", "change", "change_control", "remove", "remove_control")
SHARD = 144
GATE = .75
PRIOR_RUN = "record-e29e5522-b00a-4a0b-babd-4ee5470d144f"


def source_files():
    paths = ("cross_expression_v3.py", "cross_expression_v3_material.py", "cross_expression_v2_material.py")
    return existing.source_hashes() | {f"tests/glm5/{p}": file_sha(ROOT / "tests/glm5" / p) for p in paths}


def prior_names():
    names = set()
    for version in ("v1", "v2"):
        path = OUT.with_name(f"cross_expression_14b_{version}") / "pilot-questions.jsonl"
        names.update(row[1] for line in path.read_bytes().splitlines() for row in json.loads(line)["records"])
    return names


def prepare():
    from transformers import AutoTokenizer
    from shared.dist_protocol.natural_register_runner import snapshot

    checked_dir(OUT, 4 * 2**30, operation="Box versus code material")
    rows = pilot(AutoTokenizer.from_pretrained(existing.MODEL, local_files_only=True), prior_names())
    print(f"Validated {len(rows)} actual tokenized views. Verifying original snapshot.", flush=True)
    model_snapshot = snapshot(existing.MODEL)
    if model_snapshot != existing.SNAPSHOT:
        raise ValueError("different local Qwen3-14B snapshot")
    question = OUT / "pilot-questions.jsonl"
    with staging_file(question) as tmp, tmp.open("wb") as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")
    qhash, script = file_sha(question), file_sha(Path(__file__))
    files = source_files()
    code = digest(files)
    power = check_phase(.25, FAMILIES, .25, .025)
    power["expected_delta_pt"] = 25
    old_plan = json.loads((OUT.with_name("cross_expression_14b_v2") / "pilot-plan.json").read_bytes())
    plan = {
        "schema": "research_test_plan.v1", "kind": "real",
        "title": "Phase 3093 follow-up: box identity before rotating label selection",
        "objective": "Separate natural physical box prediction, joint symbol prediction, and conversion with supplied physical box, and localize native contributions.",
        "principle": "Within each event flip source without moving records and rotate legend. Use both correct supplied Box and opposed supplied Box in separate probes. At the final query edit B26/H36 record sources or B30/H18,H25 legend writes under identical full-sequence BF16 replay.",
        "hypothesis": "If source recovery fails, direct color fails and supplying Box can recover code. If mapping fails after Box is supplied, native legend effects or later readout can be tested separately.",
        "alternatives": "Prompt or output formatting changes, native head redundancy, context-dependent Value writes, competition from a rival record, and symbol bias can produce the same output discrepancy. Foil checks rule-following.",
        "criteria": "For each cue, require every language/style/frame cell to clear .75 for paired color source accuracy, correct-supplied Box paired map accuracy, and opposed-Box first-candidate accuracy. Report full-vocabulary first-token accuracy separately. A direct-code extension also requires .75 paired source accuracy in every cell. Expand only eligible scope. Intervention sham equals natural full logits; regional head reconstruction P95 <=.015. Compare full-tail margin effects with independently dose-matched controls (ratio .9–1.1, projected dose >.01).",
        "domains": ["KN", "RS", "GR"], "family_ids": ["phase3091.cross-expression", "temporal-binding", "record-lookup"],
        "dataset": {"id": "cross-expression-box-code", "revision": "3", "content_sha256": qhash,
                    "questions_file_sha256": qhash, "case_count": len(rows), "exposure": "new nonce events; pilot and diagnostic only",
                    "split_manifest_sha256": digest([(r["case_id"], r["family"], r["edit"]) for r in rows])},
        "acquisition": {"model_id": "Qwen3-14B", "model_snapshot": model_snapshot,
                        "tokenizer_sha256": old_plan["acquisition"]["tokenizer_sha256"], "entrypoint_sha256": script,
                        "questions_file_sha256": qhash, "inputs_sha256": digest([r["token"]["ids"] for r in rows]),
                        "code_sha256": code, "environment_sha256": digest(runtime_identity()), "seed": SEED,
                        "precision": "original BF16 with FP32 region arithmetic", "generation": {"steps": 1, "thinking": False,
                            "attention": "native SDPA", "batch": existing.BATCH, "pad": "right/common", "script_args": ["collect"]},
                        "capture": {"layers": "all", "readouts": ["final causal query"],
                                    "boundary": "all residual inputs, final pre-norm, all head regional attention, three heads full writes, full logits and distinct BF16 interventions",
                                    "targets": ["B26/H36", "B30/H18", "B30/H25"]}},
        "analysis": {"method_version": "cross-expression-v3.pilot", "code_sha256": code,
                     "scoring_sha256": digest({"gate": GATE, "arms": ARMS, "boundary": "actual tokenized next step"}),
                     "selection": {"source_files": files, "arms": ARMS, "capture_regions": REGIONS, "power": power,
                                   "source": "preselected swap for color and one direct map, B26/H36 at final query",
                                   "mapping": "both late map recipients within batch, same supplied Box and unchanged records, donor replaces pre-O legend V contribution at natural recipient QK",
                                   "controls": "rotate in head space then independently match projected physical dose; score candidate mass and full top token",
                                   "prior_run": PRIOR_RUN},
                     "required_artifact_roles": ["questions", "protocol", "case_results", "results", "native_field"]},
        "entrypoint_sha256": script, "execution_args": ["collect"],
    }
    validate_plan(plan)
    save(OUT / "pilot-plan.json", plan)
    print(digest(plan), flush=True)


def variants(z, rows):
    return np.array([[np.logaddexp.reduce(logits[row["choices"][label]]) for label in row["labels"]]
                     for logits, row in zip(z, rows, strict=True)], dtype=np.float32)


def observe(model, layer, block, p, q, k, v, heads, mask):
    t = model.t
    end = p["c"].cuda()
    batch = t.arange(len(q), device=q.device)
    alpha = model.read(q[batch, :, end].unsqueeze(2), k, mask[batch, :, end].unsqueeze(2))
    groups = p["regions"].cuda()
    mass = t.einsum("bht,brt->bhr", alpha, groups)
    if not t.allclose(mass.sum(-1), t.ones_like(mass[..., 0]), atol=5e-6, rtol=0):
        raise ValueError("invalid causal source partition")
    p["mass"].append(mass.cpu().numpy())
    writes = {}
    for h in HEADS.get(block, ()):
        val = v[:, h // model.groups].float()
        raw = (alpha[:, h, None] * groups) @ val
        width = raw.shape[-1]
        matrix = layer.self_attn.o_proj.weight[:, h * width:(h + 1) * width].float()
        ref = heads[batch, end, h].float()
        p["write"].append((raw @ matrix.T).cpu().numpy())
        p["error"].append(((raw.sum(1) - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
        writes[h] = (raw, val, matrix)
    return alpha, groups, writes


def start_arms(model, layer, block, p, x, heads, observed):
    t = model.t
    alpha, groups, writes = observed
    b = t.arange(len(x), device=x.device)
    end = p["c"].cuda()
    hh = HEADS[block]
    base = heads[b, end]
    layer_width = base.shape[-1]
    primary, remove, matrices = [], [], []
    if block == 26:
        target = t.tensor([r["target_source"] for r in p["rows"]], device=x.device)
        rival = t.tensor([r["rival"] for r in p["rows"]], device=x.device)
    else:
        related = {(r["family"], r["cue"], r["swap"], r["remap"]): j for j, r in enumerate(p["rows"])}
        donor_index = [related[r["family"], r["cue"], r["swap"], 1 - r["remap"]] for r in p["rows"]]
        donor_index = t.tensor(donor_index, device=x.device)
    for h in hh:
        raw, val, matrix = writes[h]
        matrices.append(matrix)
        if block == 26:
            aw = alpha[:, h, None] * t.stack((groups[b, target], groups[b, rival]), dim=1)
            mass = aw.sum(-1)
            means = (aw @ val) / mass.clamp_min(1e-8)[..., None]
            primary.append(mass[:, 1, None] * (means[:, 0] - means[:, 1]))
            remove.append(-raw[b, target])
        else:
            legend = REGIONS.index("legend")
            weights = alpha[:, h] * groups[:, legend]
            primary.append(t.einsum("bt,btd->bd", weights, val[donor_index] - val))
            remove.append(-raw[:, legend])
    correction = t.stack(primary, dim=1)
    deletion = t.stack(remove, dim=1)
    matrix = t.cat(matrices, dim=-1)

    def projected_norm(d):
        return (d.flatten(1) @ matrix.T).norm(dim=-1)

    def control(d):
        rotated = d.roll(17, dims=-1)
        scale = projected_norm(d) / projected_norm(rotated).clamp_min(1e-8)
        return rotated * scale[:, None, None]

    selected = base[:, list(hh), :]
    arms = (t.zeros_like(correction), correction, control(correction), deletion, control(deletion))
    before = layer.self_attn.o_proj(base.reshape(len(b), model.width))
    p["edits"], p["dose"] = [], []
    for arm in arms:
        rewritten = heads.clone()
        after = base.clone()
        after[:, list(hh), :] = (selected.float() + arm).to(heads.dtype)
        rewritten[b, end] = after
        projected = layer.self_attn.o_proj(after.reshape(len(b), model.width))
        p["dose"].append((projected.float() - before.float()).norm(dim=-1).cpu().numpy())
        p["edits"].append(model.residual(layer, x, rewritten).cpu())


def continue_arms(model, layer, p, mask, angles):
    states = []
    for state in p["edits"]:
        live = state.cuda()
        q, k, v = model.qkv(layer, live, angles)
        states.append(model.residual(layer, live, model.attention(layer, q, k, v, mask)).cpu())
    p["edits"] = states


def stream_shard(model, rows, width, done_before, total, start, emit_every=5):
    from kv_length_shape import packet
    from source_binding_resources import resources

    t = model.t
    bins = defaultdict(list)
    for index, row in enumerate(rows):
        bins[row["edit"]].append((index, row))
    panels = []
    for key, items in bins.items():
        if key == "map":
            items.sort(key=lambda x: tuple(x[1][k] for k in ("family", "cue", "swap", "remap")))
        for members in batched(items, existing.BATCH):
            indices, records = zip(*members, strict=True)
            p = packet(model, records, width)
            regions = t.zeros((len(records), len(REGIONS), width))
            for i, row in enumerate(records):
                for j, name in enumerate(REGIONS):
                    regions[i, j, row["regions"][name]] = 1.
            p.update(regions=regions, indices=indices, edit=key, field=[], mass=[], write=[], error=[])
            panels.append(p)
    for block in range(len(model.layers)):
        if block % emit_every == 0:
            done = done_before + block
            elapsed = time.monotonic() - start
            print(json.dumps({"stage": "v3_native", "done": done, "total": total, "elapsed": elapsed,
                              "eta": elapsed * (total - done) / done if done else None,
                              "cuda_allocated": t.cuda.memory_allocated(), **resources()}), flush=True)
        with model.block(block) as layer:
            for p in panels:
                x, mask = p["x"].cuda(), p["mask"].cuda()
                angles = [a.cuda() for a in p["angles"]]
                b = t.arange(len(x), device=x.device)
                p["field"].append(x[b, p["c"].cuda()].contiguous().view(t.uint16).cpu().numpy())
                q, k, v = model.qkv(layer, x, angles)
                heads = model.attention(layer, q, k, v, mask)
                observed = observe(model, layer, block, p, q, k, v, heads, mask)
                p["x"] = model.residual(layer, x, heads).cpu()
                if "edits" in p:
                    continue_arms(model, layer, p, mask, angles)
                elif (block, p["edit"]) in {(26, "source"), (30, "map")}:
                    start_arms(model, layer, block, p, x, heads, observed)
    for p in panels:
        b = t.arange(len(p["rows"]))
        end = p["c"]
        last = p["x"][b, end].cuda()
        p["field"].append(last.contiguous().view(t.uint16).cpu().numpy())
        logits = model.logits(last).float()
        p["logits"] = logits.cpu().numpy()
        if "edits" in p:
            evaluations = [model.logits(state[b, end].cuda()).float() for state in p["edits"]]
            p["match"] = (evaluations[0] == logits).all(-1).cpu().numpy()
            p["edited"] = np.stack([variants(z.cpu().numpy(), p["rows"]) for z in evaluations], axis=1)
            p["tops"] = np.stack([z.argmax(-1).cpu().numpy() for z in evaluations], axis=1)
            p["dose"] = np.stack(p["dose"], axis=1)
        else:
            p["match"] = np.zeros(len(b), dtype=np.bool_)
            p["edited"] = np.full((len(b), len(ARMS), 2), np.nan, dtype=np.float32)
            p["tops"] = np.full((len(b), len(ARMS)), -1, dtype=np.int32)
            p["dose"] = np.full((len(b), len(ARMS)), np.nan, dtype=np.float32)
    order = np.argsort(np.concatenate([p["indices"] for p in panels]))
    stacked = {k: np.concatenate([np.stack(p[k], axis=1) for p in panels])[order] for k in ("field", "mass", "write", "error")}
    return stacked | {k: np.concatenate([p[k] for p in panels])[order] for k in ("logits", "match", "edited", "tops", "dose")}


def score(rows, raw, tok):
    paired = variants(raw["logits"], rows)
    for i, row in enumerate(rows):
        sign = 1 if row["gold"] == row["labels"][0] else -1
        margin = float(sign * (paired[i, 0] - paired[i, 1]))
        top = int(raw["logits"][i].argmax())
        m = raw["mass"][i, 26, 36, [row["target_source"], row["rival"]]]
        output = {"margin": margin, "correct": margin > 0, "top": top, "top_text": tok.decode([top]),
                  "top_correct": top in row["choices"][row["gold"]], "target_rival_mass": m.tolist(),
                  "late_legend_mass": [float(raw["mass"][i, 30, h, REGIONS.index("legend")]) for h in HEADS[30]]}
        if row["edit"]:
            native = raw["edited"][i]
            output["edit"] = {"match": bool(raw["match"][i]), "dose": raw["dose"][i].tolist(),
                              "margins": (sign * (native[:, 0] - native[:, 1])).tolist(),
                              "tops": raw["tops"][i].tolist()}
        yield row | {"output": output}


def summarize(rows, errors, provenance):
    lookup = {(r["family"], r["cue"], r["swap"], r["mode"], r["remap"]): r["output"] for r in rows}
    strata = defaultdict(lambda: defaultdict(list))
    by_cue = defaultdict(lambda: defaultdict(list))
    cases = defaultdict(lambda: defaultdict(list))
    localization = defaultdict(int)
    edits = defaultdict(list)
    sham_mismatches = 0
    for r in rows:
        family, cue, swap, mode, remap = (r[k] for k in ("family", "cue", "swap", "mode", "remap"))
        key = (cue, r["language"], r["style"], r["frame"])
        out = r["output"]
        cases[cue][mode].append((out["correct"], out["top_correct"]))
        metric, value = None, None
        if mode in {"color", "direct"} and swap == 0:
            metric = mode
            alt = lookup[family, cue, 1, mode, remap]
            value = (out["correct"] and alt["correct"], out["margin"] + alt["margin"] > 0)
        if mode == "given" and remap == 0:
            metric = "given"
            alt = lookup[family, cue, swap, mode, 1]
            value = (out["correct"] and alt["correct"], out["margin"] + alt["margin"] > 0)
        if mode == "foil":
            metric, value = "foil", (out["correct"], out["top_correct"])
        if metric:
            strata[key][metric].append(value)
            by_cue[cue][metric].append(value)
        if mode == "direct":
            color = lookup[family, cue, swap, "color", 0]["correct"]
            given = lookup[family, cue, swap, "given", remap]["correct"]
            if not out["correct"]:
                localization[(cue, bool(color), bool(given))] += 1
        if (entry := out.get("edit")) is not None:
            sham_mismatches += not entry["match"]
            for arm, control in ((1, 2), (3, 4)):
                dose, cdose = entry["dose"][arm], entry["dose"][control]
                g = entry["margins"]
                passed = entry["match"] and dose > .01 and .9 <= cdose / dose <= 1.1
                edits[r["edit"], mode, ARMS[arm]].append((family, passed, g[0], g[arm], g[control]))

    def counts(v):
        return {"n": len(v), "first": int(np.sum(v, axis=0)[0]), "second": int(np.sum(v, axis=0)[1])}

    table = [{"cell": key, "counts": {m: counts(v) for m, v in cell.items()},
              "staged": all(np.mean(cell[m], axis=0)[0] >= GATE for m in ("color", "given", "foil")),
              "direct": np.mean(cell["direct"], axis=0)[0] >= GATE} for key, cell in sorted(strata.items())]
    eligible = [cue for cue in LEVELS if all(r["staged"] for r in table if r["cell"][0] == cue)]
    joint = [cue for cue in eligible if all(r["direct"] for r in table if r["cell"][0] == cue)]
    effect = []
    rng = np.random.default_rng(SEED)
    for key, group in sorted(edits.items()):
        matched = [(f, base, arm, ctl) for f, ok, base, arm, ctl in group if ok]
        families = sorted({x[0] for x in matched})
        delta = np.array([np.mean([arm - ctl for n, _, arm, ctl in matched if n == f]) for f in families])
        ci = np.quantile(delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(1), [.025, .975]).tolist() if len(delta) else []
        effect.append({"key": key, "total": len(group), "matched": len(matched), "families": len(families),
                       "edit_minus_control": float(delta.mean()) if len(delta) else None, "ci95_family": ci,
                       "correct_counts": [sum(m[i] > 0 for m in matched) for i in (1, 2, 3)],
                       "base_correct_to_wrong": [sum(m[1] > 0 and m[i] <= 0 for m in matched) for i in (2, 3)],
                       "base_wrong_to_correct": [sum(m[1] <= 0 and m[i] > 0 for m in matched) for i in (2, 3)]})
    p95 = float(np.quantile(errors, .95))
    return {"provenance": provenance, "views": len(rows), "families": len({r["family"] for r in rows}),
            "staged_eligible_cues": eligible, "joint_eligible_cues": joint, "strata": table,
            "case_counts_correct_and_top": {k: {m: counts(v) for m, v in g.items()} for k, g in cases.items()},
            "paired_counts_both_and_direction": {k: {m: counts(v) for m, v in g.items()} for k, g in by_cue.items()},
            "direct_code_errors_by_color_and_given_success": [[*k, v] for k, v in sorted(localization.items())],
            "interventions": effect, "sham_mismatches": int(sham_mismatches), "reconstruction_p95": p95,
            "technical_gate": sham_mismatches == 0 and p95 <= .015}


def identity():
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
    return {"git_sha": subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_dirty": bool(subprocess.check_output([*git, "status", "--porcelain"], cwd=ROOT)),
            "model_path": str(existing.MODEL), "model_revision": existing.SNAPSHOT, "seed": SEED}


def collect():
    if not {"AI2050_TEST_WORK_DIR", "AI2050_TEST_QUESTIONS"} <= os.environ.keys():
        raise SystemExit("Run only through the registered routine entry")
    import torch
    from kv_natural_run import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    out = Path(os.environ["AI2050_TEST_WORK_DIR"])
    path = Path(os.environ["AI2050_TEST_QUESTIONS"])
    rows = [json.loads(l) for l in path.read_bytes().splitlines()]
    plan = json.loads((path.parent / "protocol.json").read_bytes())
    if plan["dataset"]["questions_file_sha256"] != file_sha(path) or source_files() != plan["analysis"]["selection"]["source_files"]:
        raise ValueError("frozen code or input identity differs")
    print("Verifying snapshot before CUDA", flush=True)
    if not torch.cuda.is_available() or snapshot(existing.MODEL) != existing.SNAPSHOT:
        raise ValueError("required CUDA or snapshot unavailable")
    start = time.monotonic()
    results, error, artifacts = [], [], []
    print(f"Starting {len(rows)} original and selected intervention views", flush=True)
    with GpuLease(), torch.inference_mode():
        torch.set_num_threads(4)
        torch.manual_seed(SEED)
        model = Engine()
        try:
            blocks = len(model.layers)
            width = max(len(r["token"]["ids"]) for r in rows)
            with (out / "case_results.jsonl").open("wb") as stream:
                for j, members in enumerate(batched(rows, SHARD)):
                    raw = stream_shard(model, members, width, j * blocks, math.ceil(len(rows) / SHARD) * blocks, start)
                    raw["case_ids"] = np.array([r["case_id"] for r in members])
                    target = check_write(out / f"v3-native-{j:03d}.npz", sum(x.nbytes for x in raw.values()) + 2**20)
                    with staging_file(target) as tmp, tmp.open("wb") as handle:
                        np.savez(handle, **raw)
                    artifacts.append({"path": target.name, "role": "native_field", "retention": "important"})
                    save(out / "artifacts.json", {"schema": "research_test_files.v1", "files": artifacts})
                    for result in score(members, raw, model.tok):
                        stream.write(canonical(result) + b"\n")
                        results.append(result)
                    stream.flush()
                    error.extend(raw["error"].ravel().tolist())
                    print(f"Saved {len(results)}/{len(rows)}", flush=True)
        finally:
            model.close()
    report = summarize(results, error, identity())
    save(out / "conclusion.json", report)
    print(json.dumps({k: report[k] for k in ("views", "staged_eligible_cues", "joint_eligible_cues", "technical_gate")}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        collect()
    else:
        raise SystemExit("Expected prepare or collect")
