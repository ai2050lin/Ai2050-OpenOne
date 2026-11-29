"""Registered BF16 cue, answer-code, and source-write calibration on Qwen3-14B."""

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

import cross_expression_pilot as prior
from cross_expression_v2_material import HEAD, N, SEED, views
from deploy.storage_policy import checked_dir, check_write, staging_file
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan
from tools.power_analysis import check_phase

OUT = ROOT / "tests/glm5/result/cross_expression_14b_v2"
ARMS = ("sham", "route", "value", "control", "remove_target")
GATE = .75


def sources():
    return prior.source_hashes() | {p: file_sha(ROOT / p) for p in
                                   ("tests/glm5/cross_expression_v2.py", "tests/glm5/cross_expression_v2_material.py")}


def prepare():
    from transformers import AutoTokenizer
    from shared.dist_protocol.natural_register_runner import snapshot

    checked_dir(OUT, 3 * 2**30)
    tok = AutoTokenizer.from_pretrained(prior.MODEL, local_files_only=True)
    published = (prior.OUTPUT / "pilot-questions.jsonl").read_bytes().splitlines()
    previous = {r[1] for line in published for r in json.loads(line)["records"]}
    rows = views(tok, previous)
    print(f"Validated {len(rows)} cases and {sum(r['intervene'] for r in rows)} edit sites; hashing original model", flush=True)
    model_hash = snapshot(prior.MODEL)
    if model_hash != prior.SNAPSHOT:
        raise ValueError("Qwen3-14B snapshot differs")
    old = json.loads((prior.OUTPUT / "pilot-plan.json").read_bytes())
    questions = OUT / "pilot-questions.jsonl"
    with staging_file(questions) as tmp, tmp.open("wb") as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")
    entry = file_sha(Path(__file__))
    question_sha = file_sha(questions)
    source_files = sources()
    code_sha = digest(source_files)
    domains = ["KN", "RS", "GR"]
    plan = {
        "schema": "research_test_plan.v1", "kind": "real",
        "title": "Phase 3092 follow-up: explicit current vs numeric time, recoded answers and native read/write",
        "objective": "Calibrate source choice across cue type and answer-code permutation, and discriminate localized routing, value and output coding effects.",
        "principle": "Keep record order and physical boxes fixed within event. Swap which target record is current independently of swapping the two answer symbols in the post-record legend.",
        "hypothesis": "A source-linked preference follows the cue swap; a symbol-linked preference persists when the answer map is reversed. Equal-dose native B26/H36 routing, value and control interventions separate local explanations.",
        "alternatives": "A late mapping or decision preference, wrong source read, weak source write, alternate heads, syntax/genre effects and grouped BF16 replay errors can all affect the answer.",
        "criteria": "Natural gate per frame/language/genre/cue (both maps pooled over independent families, also report maps): paired direction and both-answer-correct rates >=.75; report single-token accuracy independently. "
                    "Technical gate: B26/H36 edit sham must reproduce all candidate logits exactly; selected-head reconstruction P95 <=.015. "
                    "Edit contrasts are measured on prospectively selected views, report family interval and all outcomes; direction-correct errors are diagnostic strata only. "
                    "An effect is localized to this head at this query. A null cannot establish a shared downstream mechanism.",
        "domains": domains, "family_ids": ["phase3091.cross-expression", "temporal-binding", "record-lookup"],
        "dataset": {"id": "cross-expression-14b-v2", "revision": "2", "content_sha256": question_sha,
                    "questions_file_sha256": question_sha, "case_count": len(rows),
                    "split_manifest_sha256": digest([(r["case_id"], r["family"], r["intervene"]) for r in rows]),
                    "exposure": "new nonce names disjoint from v1; pilot and diagnostic only"},
        "acquisition": {
            "model_id": "Qwen3-14B", "model_snapshot": model_hash, "tokenizer_sha256": old["acquisition"]["tokenizer_sha256"],
            "inputs_sha256": digest([r["token"]["ids"] for r in rows]), "code_sha256": code_sha,
            "environment_sha256": digest(runtime_identity()), "precision": "original BF16; FP32 read and write reconstruction",
            "seed": SEED, "entrypoint_sha256": entry, "questions_file_sha256": question_sha,
            "generation": {"steps": 1, "thinking": False, "attention": "native SDPA", "batch": prior.BATCH,
                           "pad": "right, common width", "script_args": ["collect"]},
            "capture": {"layers": "all", "readouts": ["final Answer marker"],
                        "boundary": "all block input residuals and final pre-norm residual, attention mass, native head writes, full logits and fixed-shape intervention replay",
                        "targets": [f"B{l}/H{h}" for l, heads in prior.HEADS.items() for h in heads]},
        },
        "analysis": {"method_version": "cross-expression-v2.pilot", "code_sha256": code_sha,
                     "scoring_sha256": digest({"gate": GATE, "arms": ARMS, "effect": "correct-box logsumexp logit margin"}),
                     "selection": {"source_files": source_files, "forbidden_holdout_access": True,
                                   "arms": ARMS, "edited_head": "B26/H36", "intervene": "one fixed frame and map per family",
                                   "dose": "V and control norm matched to route in projected residual space, amplification capped at 2; post-BF16 norm ratio in [0.90,1.10] required",
                                   "power": check_phase(.20, N, .20, .05),
                                   "v1_run": "record-eca1c6c6-de34-44d6-9f41-6276e0f2a864"},
                     "required_artifact_roles": ["questions", "protocol", "case_results", "results", "native_field"]},
        "entrypoint_sha256": entry, "execution_args": ["collect"],
    }
    validate_plan(plan)
    save(OUT / "pilot-plan.json", plan)
    print(digest(plan), flush=True)


def source_deltas(model, layer, panel, q, k, v, mask):
    t = model.t
    b = t.arange(len(q), device=q.device)
    end = panel["c"].cuda()
    h = HEAD[1]
    alpha = model.read(q[b, :, end].unsqueeze(2), k, mask[b, :, end].unsqueeze(2))[:, h]
    group = panel["regions"].cuda()
    target = t.tensor([r["target_source"] for r in panel["rows"]], device=q.device)
    rival = t.tensor([r["rival"] for r in panel["rows"]], device=q.device)
    aw = alpha[:, None, :] * t.stack((group[b, target], group[b, rival]), dim=1)
    sums = aw.sum(-1)
    writes = aw @ v[:, h // model.groups].float()
    basis = writes / sums.clamp_min(1e-8)[..., None]
    route = sums[:, 1, None] * (basis[:, 0] - basis[:, 1])
    proj = layer.self_attn.o_proj.weight[:, h * route.shape[-1]:(h + 1) * route.shape[-1]].float()
    dose = (route @ proj.T).norm(dim=-1)
    value = writes[:, 0]
    control = value.roll(17, dims=-1)
    value_scale = (dose / (value @ proj.T).norm(dim=-1).clamp_min(1e-8)).clamp(max=2.)
    control_scale = dose / (control @ proj.T).norm(dim=-1).clamp_min(1e-8)
    return (t.zeros_like(route), route, value_scale[:, None] * value, control_scale[:, None] * control, -value)


def step_edited(model, layer, block, panel, x, q, k, v, heads, mask):
    t = model.t
    end = panel["c"].cuda()
    b = t.arange(len(x), device=x.device)
    if block == HEAD[0]:
        effects = source_deltas(model, layer, panel, q, k, v, mask)
        h = HEAD[1]
        enabled = t.tensor([r["intervene"] for r in panel["rows"]], device=x.device)
        clean_proj = layer.self_attn.o_proj(heads[b, end].reshape(len(b), model.width))
        dose = []
        states = []
        local = []
        for effect in effects:
            edited = heads.clone()
            edited[b, end, h] = (heads[b, end, h].float() + effect * enabled[:, None]).to(heads.dtype)
            out = layer.self_attn.o_proj(edited[b, end].reshape(len(b), model.width))
            dose.append((out.float() - clean_proj.float()).norm(dim=-1).cpu().numpy())
            local.append(candidate_logits(model.logits(x[b, end] + out), panel["rows"]))
            states.append(model.residual(layer, x, edited).cpu())
        panel.update(edits=states, dose=dose, local=local)
    elif "edits" in panel:
        next_states = []
        angles = [a.cuda() for a in panel["angles"]]
        for state in panel["edits"]:
            live = state.cuda()
            eq, ek, ev = model.qkv(layer, live, angles)
            next_states.append(model.residual(layer, live, model.attention(layer, eq, ek, ev, mask)).cpu())
        panel["edits"] = next_states


def candidate_logits(logits, rows):
    import numpy as np

    z = logits.float().cpu().numpy()
    return np.array([[np.logaddexp.reduce(l[r["choices"][symbol]]) for symbol in r["alphabet"]]
                     for l, r in zip(z, rows, strict=True)])


def collect_shard(model, rows, width, done_before, total, started):
    import numpy as np
    from kv_length_shape import packet
    from source_binding_resources import resources

    t = model.t
    panels = []
    # Keep the edited and unedited batches separate so few full-sequence panels require replay.
    ordered = sorted(enumerate(rows), key=lambda item: not item[1]["intervene"])
    for group in batched(ordered, prior.BATCH):
        indices, members = zip(*group, strict=True)
        p = packet(model, members, width)
        spans = t.zeros((len(members), 6, width), dtype=t.float32)
        for j, row in enumerate(members):
            for r, name in enumerate(prior.REGIONS):
                spans[j, r, row["regions"][name]] = 1.
        p.update(regions=spans, field=[], mass=[], write=[], replay_error=[], indices=indices)
        panels.append(p)
    for block in range(len(model.layers)):
        if block % 5 == 0:
            elapsed = time.monotonic() - started
            current = done_before + block
            print(json.dumps({"stage": "v2_native", "done": current, "total": total,
                              "elapsed_s": elapsed, "eta_s": elapsed * (total - current) / current if current else None,
                              "cuda_allocated": t.cuda.memory_allocated(), **resources()}), flush=True)
        with model.block(block) as layer:
            for p in panels:
                x, mask = p["x"].cuda(), p["mask"].cuda()
                b = t.arange(len(x), device=x.device)
                p["field"].append(x[b, p["c"].cuda()].contiguous().view(t.uint16).cpu().numpy())
                q, k, v = model.qkv(layer, x, [a.cuda() for a in p["angles"]])
                heads = model.attention(layer, q, k, v, mask)
                prior.measure_regions(model, layer, block, p, q, k, v, heads, mask)
                p["x"] = model.residual(layer, x, heads).cpu()
                if block >= HEAD[0] and any(r["intervene"] for r in p["rows"]):
                    step_edited(model, layer, block, p, x, q, k, v, heads, mask)
    for p in panels:
        b = t.arange(len(p["rows"]))
        end = p["c"]
        last = p["x"][b, end].cuda()
        p["field"].append(last.contiguous().view(t.uint16).cpu().numpy())
        logits = model.logits(last).float()
        p["logits"] = logits.cpu().numpy()
        if "edits" in p:
            replay = [model.logits(x[b, end].cuda()).float() for x in p["edits"]]
            p["native_match"] = (replay[0] == logits).all(-1).cpu().numpy()
            p["edited"] = np.stack([candidate_logits(z, p["rows"]) for z in replay], axis=1)
        else:
            p["native_match"] = np.full(len(b), False)
            p["edited"] = np.full((len(b), len(ARMS), 2), np.nan, dtype=np.float32)
            for key, shape in (("dose", (len(b),)), ("local", (len(b), 2))):
                p[key] = [np.full(shape, np.nan, dtype=np.float32) for _ in ARMS]
    idx = np.argsort(np.concatenate([p["indices"] for p in panels]))
    raw = {key: np.concatenate([np.stack(p[key], axis=1) for p in panels])[idx]
           for key in ("field", "mass", "write", "replay_error", "dose", "local")}
    return raw | {key: np.concatenate([p[key] for p in panels])[idx] for key in ("logits", "edited", "native_match")}


def score(rows, raw, tok):
    import numpy as np

    natural = candidate_logits_from_np(raw["logits"], rows)
    index = list(prior.HEADS).index(HEAD[0])
    write_index = sum(len(h) for l, h in prior.HEADS.items() if l < HEAD[0])
    for j, row in enumerate(rows):
        z = raw["logits"][j]
        top = int(z.argmax())
        sign = 1 if row["gold"] == row["alphabet"][0] else -1
        margin = float(natural[j, 0] - natural[j, 1])
        target, rival = row["target_source"], row["rival"]
        attention = raw["mass"][j, HEAD[0], HEAD[1], [target, rival]]
        write = raw["write"][j, write_index, [target, rival]]
        output = {"top": top, "text": tok.decode([top]), "first_symbol_margin": margin,
                  "gold_margin": sign * margin, "first_token_correct": top in row["choices"][row["gold"]],
                  "forced_correct": sign * margin > 0, "target_rival_mass": attention.tolist(),
                  "target_rival_write_norm": np.linalg.norm(write, axis=-1).tolist()}
        if row["intervene"]:
            edit = raw["edited"][j]
            local = raw["local"][j]
            output["edit"] = {"native_match": bool(raw["native_match"][j]),
                              "dose": raw["dose"][j].tolist(),
                              "gold_margins": (sign * (edit[:, 0] - edit[:, 1])).tolist(),
                              "local_gold_margins": (sign * (local[:, 0] - local[:, 1])).tolist()}
        yield row | {"output": output}


def candidate_logits_from_np(logits, rows):
    import numpy as np

    return np.array([[np.logaddexp.reduce(l[r["choices"][s]]) for s in r["alphabet"]]
                     for l, r in zip(logits, rows, strict=True)])


def analyze(results, errors, provenance):
    import numpy as np

    pairs = defaultdict(list)
    symbol_pairs = defaultdict(list)
    lookup = {(r["family"], *r["factors"]): r for r in results}
    for row in results:
        frame, cue, swap, remap = row["factors"]
        out = row["output"]
        key = (frame, cue, row["language"], row["style"])
        if swap == 0:
            other = lookup[(row["family"], frame, cue, 1, remap)]["output"]
            a, b = out["gold_margin"], other["gold_margin"]
            pairs[key].append((a + b > 0, min(a, b) > 0))
        if remap == 0:
            other = lookup[(row["family"], frame, cue, swap, 1)]["output"]
            a, b = out["gold_margin"], other["gold_margin"]
            symbol_pairs[(cue, row["alphabet"])].append(((out["first_symbol_margin"] + other["first_symbol_margin"]) / 2,
                                                         min(a, b) > 0, a + b > 0))
    strata = [{"key": key, "pairs": len(vals), "direction": float(np.mean(vals, axis=0)[0]),
               "both": float(np.mean(vals, axis=0)[1]), "pass": bool(np.min(np.mean(vals, axis=0)) >= GATE)}
              for key, vals in sorted(pairs.items())]
    cohorts = defaultdict(list)
    edit_count = 0
    sham_mismatches = 0
    for row in results:
        out = row["output"]
        edit = out.get("edit")
        if edit is None:
            continue
        edit_count += 1
        if not edit["native_match"]:
            sham_mismatches += 1
            continue
        doses = np.array(edit["dose"])
        if doses[1] <= .01 or not np.all((.9 <= doses[2:4] / doses[1]) & (doses[2:4] / doses[1] <= 1.1)):
            continue
        gold_margins = np.array(edit["gold_margins"])
        local = np.array(edit["local_gold_margins"])
        label = "correct" if out["forced_correct"] else "incorrect"
        cohorts[label].append((row["family"], gold_margins - gold_margins[0], local - local[0],
                               gold_margins, out["target_rival_mass"][0] > out["target_rival_mass"][1]))
    groups = {}
    rng = np.random.default_rng(SEED)
    for label, entries in cohorts.items():
        families = sorted({e[0] for e in entries})
        family_delta = np.stack([np.mean([e[1] for e in entries if e[0] == f], axis=0) for f in families])
        boot = np.mean(family_delta[rng.integers(0, len(families), size=(2000, len(families)))], axis=1)
        groups[label] = {"cases": len(entries), "families": len(families),
                         "final_mean_margin_delta": family_delta.mean(0).tolist(),
                         "final_delta_95CI_family": np.quantile(boot, [.025, .975], axis=0).tolist(),
                         "post_attention_mean_lens_delta": np.stack([e[2] for e in entries]).mean(0).tolist(),
                         "positive_final_margin_by_arm": (np.stack([e[3] for e in entries]) > 0).sum(0).tolist(),
                         "target_outweighs_rival_before_edit": sum(e[4] for e in entries)}
    p95 = float(np.quantile(errors, .95))
    return {"provenance": provenance, "cases": len(results), "families": N,
            "forced_correct": sum(r["output"]["forced_correct"] for r in results),
            "first_token_correct": sum(r["output"]["first_token_correct"] for r in results),
            "strata": strata, "behavior_gate": len(strata) == 24 and all(s["pass"] for s in strata),
            "symbol_rotation": [{"cue_alphabet": k, "pairs": len(v), "raw_symbol_bias_logit": float(np.mean(v, axis=0)[0]),
                                 "both": float(np.mean(v, axis=0)[1]), "direction": float(np.mean(v, axis=0)[2])}
                                for k, v in sorted(symbol_pairs.items())],
            "intervention_arms": ARMS, "intervened": edit_count, "sham_mismatches": sham_mismatches,
            "selected_head_reconstruction_p95": p95, "technical_gate": sham_mismatches == 0 and p95 <= .015,
            "dose_matched_interventions": groups}


def collect():
    if not {"AI2050_TEST_WORK_DIR", "AI2050_TEST_QUESTIONS"} <= os.environ.keys():
        raise SystemExit("Use the formally registered routine runner")
    import numpy as np
    import torch
    from kv_natural_run import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    out = Path(os.environ["AI2050_TEST_WORK_DIR"])
    path = Path(os.environ["AI2050_TEST_QUESTIONS"])
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    plan = json.loads((path.parent / "protocol.json").read_bytes())
    if len(rows) != N * 16 or plan["dataset"]["questions_file_sha256"] != file_sha(path) or sources() != plan["analysis"]["selection"]["source_files"]:
        raise ValueError("frozen code or materials have changed")
    print("Verifying model identity before CUDA", flush=True)
    if not torch.cuda.is_available() or snapshot(prior.MODEL) != prior.SNAPSHOT:
        raise ValueError("CUDA or original snapshot unavailable")
    results, errors, artifacts = [], [], []
    start = time.monotonic()
    print(f"Starting {len(rows)} v2 views with fixed-shape BF16 replay", flush=True)
    with GpuLease(), torch.inference_mode():
        torch.set_num_threads(4)
        torch.manual_seed(SEED)
        model = Engine()
        try:
            n_layers = len(model.layers)
            width = max(len(r["token"]["ids"]) for r in rows)
            with (out / "case_results.jsonl").open("wb") as stream:
                for j, group in enumerate(batched(rows, prior.SHARD)):
                    raw = collect_shard(model, group, width, j * n_layers, n_layers * math.ceil(len(rows) / prior.SHARD), start)
                    raw["case_ids"] = np.array([r["case_id"] for r in group])
                    target = check_write(out / f"v2-native-{j:03d}.npz", sum(x.nbytes for x in raw.values()) + 2**20)
                    with staging_file(target) as tmp, tmp.open("wb") as file:
                        np.savez(file, **raw)
                    artifacts.append({"path": target.name, "role": "native_field", "retention": "important"})
                    save(out / "artifacts.json", {"schema": "research_test_files.v1", "files": artifacts})
                    errors.extend(raw["replay_error"].ravel().tolist())
                    for result in score(group, raw, model.tok):
                        stream.write(canonical(result) + b"\n")
                        results.append(result)
                    stream.flush()
                    print(f"Saved {len(results)}/{len(rows)}", flush=True)
        finally:
            model.close()
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
    prov = {"git_sha": subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_dirty": bool(subprocess.check_output([*git, "status", "--porcelain"], cwd=ROOT)),
            "model_path": str(prior.MODEL), "model_revision": prior.SNAPSHOT, "seed": SEED}
    summary = analyze(results, errors, prov)
    save(out / "conclusion.json", summary)
    print(json.dumps({k: summary[k] for k in ("cases", "behavior_gate", "technical_gate", "sham_mismatches")}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        collect()
    else:
        raise SystemExit("Expected prepare or collect")
