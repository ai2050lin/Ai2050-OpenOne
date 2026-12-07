"""Discovery-only pole calibration on a verified B39 collection, using the frozen 14B pilot."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from urllib.parse import urlencode

import numpy as np
from filelock import FileLock
from tokenizers import Tokenizer

from qwen14_goodfire_parity_inventory import INDEX, OUT, ROOT, SNAPSHOT, WIDTH
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha

WORK = OUT / "b39-flower-discovery-v1"
SOURCE = "routine-run-2agl8s1y-1795750047622315200"
RAW = ROOT / "tests/gpt5/result/routine-work/run-2agl8s1y"
EARLY = "record-35018544-7b1b-4897-a434-906dbea9636c"
TOKENIZER = ROOT / "models/hf/Qwen3-14B/tokenizer.json"
BATCHES = [f"discovery-{offset}-B39.npz" for offset in (0, 96, 192)]
METHOD = "qwen14-pilot-b39-flower-pole-calibration.v1"
RULE = {
    "scope": "196 released discovery prompts only, 49 genus-pair families, two species and two prompt frames per family. "
             "Last visible prompt token only; independent alternative source, not the natural-text parent. Do not open confirm or reserve. "
             "Use the ten preregistered B39 pilot units and both signs; no new forward.",
    "examples": "Positive signed amplitude at or above pooled signed p97, maximum 4 distinct families, ties by case ID. "
                "Controls lowest absolute A at same frame, last token ID and absolute unpadded position, at most median absolute A "
                "and below the support absolute A. All support/control families pairwise disjoint within a pole. No backfill.",
    "candidate": "For each family average signed A over its two species separately in each wording. Compute family differences and report both directions. "
                 "A wording-specific candidate requires at least 3 matched independent support/control pairs, >=75% of all 49 families "
                 "with strictly greater mean signed A in one wording AND positive mean signed A in that wording, and the median signed "
                 "improvement in that direction at least half the pooled A interquartile range and strictly positive. Show all ties and contrary families. "
                 "Interpret as a retrospective contrast of two whole prompts only. No independent holdout, causal promotion or accepted label.",
}


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path, rows):
    staging = path.with_suffix(".partial")
    with staging.open("wb") as stream:
        for row in rows:
            stream.write(canonical(row) + b"\n")
    staging.replace(path)


def source_plan(client):
    index = read(OUT / "source-inventory.json")
    pilot_path = OUT / "pilot-addresses.json"
    if (index["snapshot"] != SNAPSHOT or file_sha(INDEX) != index["index_sha256"]
            or file_sha(pilot_path) != index["pilot_address_sha256"] or read(pilot_path)["snapshot"] != SNAPSHOT):
        raise ValueError("Pilot or model inventory changed")
    rows = [r for r in read(pilot_path)["rows"] if r["block"] == 39]
    units = sorted({r["unit"] for r in rows})
    if (len(units) != 10 or len(rows) != 20 or min(units) < 0 or max(units) >= WIDTH
            or {(r["unit"], r["pole"]) for r in rows} != {(u, s) for u in units for s in ("positive", "negative")}):
        raise ValueError("B39 pilot address mismatch")
    parent = client.request("/runs/" + SOURCE)
    receipt = client.request("/runs/" + SOURCE + "/receipt?verify=true")
    plan = read(RAW / "protocol.json")
    if (parent["state"] != "completed" or parent["archive_state"] != "server_verified" or parent["plan_sha"] != digest(plan)
            or receipt["run_id"] != SOURCE or not receipt["readback_verified"]
            or receipt["receipt_sha256"] != read(RAW / "server-receipt.json")["receipt_sha256"]
            or plan["acquisition"]["model_snapshot"] != SNAPSHOT or file_sha(TOKENIZER) != plan["acquisition"]["tokenizer_sha256"]):
        raise ValueError("Source registration, snapshot or tokenizer differs")
    available = {a["name"]: a["sha256"] for a in receipt["artifacts"] if a["availability"] == "uploaded"}
    names = ["protocol.json", "questions.jsonl", *BATCHES]
    hashes = {n: file_sha(RAW / n) for n in names}
    if any(available.get(n) != h for n, h in hashes.items()) or hashes["questions.jsonl"] != plan["dataset"]["content_sha256"]:
        raise ValueError("Missing or changed original source")
    selection = {"source_run_id": SOURCE, "source_receipt_sha256": receipt["receipt_sha256"],
                 "source_artifacts_sha256": hashes, "pilot_sha256": file_sha(pilot_path), "units": units, "rules": RULE}
    protocol = {**plan, "title": "14B 固定校准地址的 B39 花色问句双极语境与同位置弱响应",
                "objective": "为冻结的十个末层单元复用已归档的发现题，核对两极的真实值、负例和两种问法的差异。",
                "hypothesis": "部分极在不同属对上对同一问法表现出可重复的同向响应。", "principle": RULE["examples"],
                "criteria": RULE["candidate"], "alternatives": "绝对位置、模板用词、题目家族和单侧缺乏幅度都可能解释观察。",
                "analysis": {"method_version": METHOD, "code_sha256": file_sha(Path(__file__)), "scoring_sha256": digest(RULE),
                             "required_artifact_roles": ["questions", "native_field"], "selection": selection}}
    return protocol, receipt, rows


def prepare(client):
    plan, source, _ = source_plan(client)
    early = client.request("/runs/" + EARLY)
    history = {}
    for record in ("memo-claude-382-77b5aca22622", "memo-claude-427-7f3baff9d8a1"):
        history[record] = client.request("/history/" + record)
    query = client.request("/runs?" + urlencode({"method": METHOD, "snapshot": SNAPSHOT}))
    save(WORK / "history.private.json", {"history": history, "method_matches": [r["id"] for r in query["items"]],
                                        "early_state": early["archive_state"], "early_run": EARLY})
    ack = client.preflight(plan)
    if not any(r["run_id"] == SOURCE and "same_acquisition_key" in r["reasons"] for r in ack["matches"]):
        raise ValueError("Formal preflight did not match the verified parent")
    save(WORK / "protocol.json", plan)
    save(WORK / "source-receipt.json", source)
    save(WORK / "preflight.json", ack)
    print("formal preflight", ack["preflight_id"], "early archive", early["archive_state"], flush=True)


def discovery_inputs():
    # The parent serializes compact JSON. Only deserialize released rows.
    with (RAW / "questions.jsonl").open("rb") as f:
        qs = [json.loads(line) for line in f if b'"stage":"discovery"' in line]
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    families = defaultdict(list)
    for q in qs:
        if (q["stage"] != "discovery" or q["cohort"] != "discovery" or q["position"] != "last prompt token"
                or q["case_id"] != f"discovery/{q['family_id']}/{q['frame']}/{q['noun']}"
                or tokenizer.encode(q["actual_input"], add_special_tokens=False).ids != q["input_ids"]):
            raise ValueError("Discovery stage, native address or tokenization differs")
        families[q["family_id"]].append((q["noun"], q["frame"]))
    if len(qs) != 196 or len(families) != 49 or len({q["case_id"] for q in qs}) != 196:
        raise ValueError("Discovery family count differs")
    for pairs in families.values():
        nouns = {name for name, _ in pairs}
        if len(nouns) != 2 or len(pairs) != 4 or set(pairs) != {(n, f) for n in nouns for f in (0, 1)}:
            raise ValueError("Incomplete within-family comparison")
    return qs, tokenizer


def read_fields(qs, units):
    ids, fields = [], {"g": [], "u": [], "a": []}
    for batch in BATCHES:
        with np.load(RAW / batch, allow_pickle=False) as z:
            names = z["ids"].tolist()
            ids.extend(names)
            for key, parts in fields.items():
                data = z[key]
                if data.dtype != np.uint16 or data.shape != (len(names), WIDTH):
                    raise ValueError("Native field shape or precision differs")
                values = (data[:, units].astype(np.uint32) << 16).view(np.float32)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite native value")
                parts.append(values)
    if ids != [q["case_id"] for q in qs]:
        raise ValueError("Prompt/native batch order mismatch")
    return {k: np.concatenate(v) for k, v in fields.items()}


def summarize_pole(qs, amplitude, sign):
    signed = amplitude * sign
    cutoff = float(np.quantile(signed, 0.97))
    weak = float(np.median(np.abs(amplitude)))
    used, supports = set(), []
    for i in sorted(range(len(qs)), key=lambda j: (-signed[j], qs[j]["case_id"])):
        family = qs[i]["family_id"]
        if signed[i] > 0 and signed[i] >= cutoff and family not in used:
            used.add(family)
            supports.append(i)
            if len(supports) == 4:
                break
    pairs = []
    for i in supports:
        q = qs[i]
        candidates = [j for j, r in enumerate(qs) if r["family_id"] not in used and r["frame"] == q["frame"]
                      and r["input_ids"][-1] == q["input_ids"][-1] and len(r["input_ids"]) == len(q["input_ids"])
                      and abs(amplitude[j]) <= weak and abs(amplitude[j]) < abs(amplitude[i])]
        j = min(candidates, key=lambda k: (abs(amplitude[k]), qs[k]["case_id"])) if candidates else None
        if j is not None:
            used.add(qs[j]["family_id"])
        pairs.append((i, j))
    grouped = defaultdict(lambda: [[], []])
    for i, q in enumerate(qs):
        grouped[q["family_id"]][q["frame"]].append(float(signed[i]))
    measures = {f: [float(np.mean(v)) for v in frames] for f, frames in grouped.items()}
    count = sum(j is not None for _, j in pairs)
    spread = float(np.quantile(amplitude, .75) - np.quantile(amplitude, .25))
    contrasts = []
    for f in (0, 1):
        delta = {k: v[f] - v[1-f] for k, v in measures.items()}
        concordant = [k for k, v in delta.items() if v > 0 and measures[k][f] > 0]
        median = float(np.median(list(delta.values())))
        passed = count >= 3 and len(concordant) >= .75 * len(grouped) and median > 0 and median >= spread / 2
        contrasts.append({"favoured_frame": f, "families_total": len(grouped), "direction_and_sign_agree": len(concordant),
                          "tied_families": sum(v == 0 for v in delta.values()), "median_signed_advantage": median,
                          "exceptions": sorted(set(grouped) - set(concordant)), "candidate_gate_passed": passed})
    return pairs, {"signed_tail_p97": cutoff, "median_abs_A": weak, "IQR_A": spread, "matched_pairs": count,
                   "support_count": len(supports), "signed_positive_rows": int((signed > 0).sum()), "wording_contrasts": contrasts}


def extract(plan, rows, run):
    qs, tokenizer = discovery_inputs()
    units = plan["analysis"]["selection"]["units"]
    fields = read_fields(qs, units)
    records, evidence = [], []
    for row in rows:
        unit, pole = row["unit"], row["pole"]
        col = units.index(unit)
        pairs, info = summarize_pole(qs, fields["a"][:, col], 1 if pole == "positive" else -1)

        def example(i):
            if i is None:
                return None
            q = qs[i]
            ids = q["input_ids"]
            return {"case_id": q["case_id"], "family_id": q["family_id"], "frame": q["frame"], "position": len(ids)-1,
                    "last_token": ids[-1], "prefix_ids_sha256": digest(ids), "window_ids": ids[-32:],
                    "window": tokenizer.decode(ids[-32:], skip_special_tokens=False), "prompt": q["prompt"],
                    "activation": {k: float(v[i, col]) for k, v in fields.items()}}

        candidate = next((item for item in info["wording_contrasts"] if item["candidate_gate_passed"]), None)
        names = ["库存清单与插画师", "野外笔记与读者"]
        description = None
        if candidate is not None:
            f = candidate["favoured_frame"]
            description = f"在这两种花色问句的答前位置，预测同一属对的{name_for_pole(pole)}在「{names[f]}」问法比「{names[1-f]}」更强。"
        records.append({"snapshot": SNAPSHOT, "block": 39, "unit": unit, "pole": pole, "run_id": run,
                        "source_run": SOURCE, "inventory_source_run": row["source_run"], "split": "exposed_discovery",
                        "boundary": "mlp.down_proj.input at last visible prompt token", "candidate_description": description,
                        "accepted_label": None, **info, "pairs": [{"support": example(i), "control": example(j)} for i,j in pairs]})
    for i, q in enumerate(qs):
        evidence.append({"case_id": q["case_id"], "family_id": q["family_id"], "frame": q["frame"], "position": len(q["input_ids"])-1,
                         "unit_order": units, **{k: v[i].tolist() for k,v in fields.items()}})
    jsonl(WORK / "questions.jsonl", qs)
    jsonl(WORK / "case_results.jsonl", records)
    jsonl(WORK / "native-unit-rows.jsonl", evidence)
    reopened = [json.loads(line) for line in (WORK / "case_results.jsonl").read_bytes().splitlines()]
    if reopened != records or len({(r["block"], r["unit"], r["pole"]) for r in reopened}) != 20:
        raise ValueError("Pilot packet readback failed")
    return {"run_id": run, "source_run": SOURCE, "model_snapshot": SNAPSHOT, "prompts": len(qs), "families": 49,
            "pilot_poles": len(records), "poles_with_support": sum(r["support_count"] > 0 for r in records),
            "supports": sum(r["support_count"] for r in records), "matched_pairs": sum(r["matched_pairs"] for r in records),
            "poles_with_three_matches": sum(r["matched_pairs"] >= 3 for r in records),
            "exploratory_wording_candidates": sum(r["candidate_description"] is not None for r in records),
            "accepted_labels_added": 0, "qualified_deep_cards_added": 0, "independent_holdouts": 0, "interventions": 0}


def name_for_pole(pole):
    return "正向激活" if pole == "positive" else "负向激活幅度"


def execute(client):
    plan, source, rows = source_plan(client)
    pf = read(WORK / "preflight.json")
    if (digest(plan) != pf["plan_sha256"] or plan != read(WORK / "protocol.json")
            or source["receipt_sha256"] != read(WORK / "source-receipt.json")["receipt_sha256"]):
        raise ValueError("Refresh preflight after protocol or source change")
    run = "q14-pilot-b39-flower-" + digest(plan)[:18]
    matches = [r for r in pf["matches"] if "same_analysis_key" in r["reasons"]]
    if any(r["run_id"] != run for r in matches):
        raise ValueError("Another exact analysis exists; reuse its results")
    if (WORK / "registration.json").exists():
        registered = client.request("/runs/" + run)
    else:
        registered = client.start(pf, run, "analysis_only", "使用原有发现题为固定 B39 校准地址提取双极语境和精确对照。", SOURCE)
        save(WORK / "registration.json", registered)
    if registered["source_run_id"] != SOURCE or registered["decision"] != "analysis_only" or registered["plan_sha"] != digest(plan):
        raise ValueError("Unexpected run registration")
    if registered["state"] != "running":
        receipt = client.request("/runs/" + run + "/receipt?verify=true")
        if (receipt["readback_verified"] and registered["state"] == "completed"
                and all((WORK / a["name"]).is_file() and file_sha(WORK / a["name"]) == a["sha256"]
                        for a in receipt["artifacts"])):
            save(WORK / "server-receipt.json", receipt)
            return
        raise ValueError("Resolve prior terminal run before another attempt")
    started = time.monotonic()
    shutil.copyfile(__file__, WORK / Path(__file__).name)
    summary = extract(plan, rows, run)
    elapsed = time.monotonic() - started
    save(WORK / "conclusion.json", {**summary, "extraction_seconds": elapsed})
    save(WORK / "reproducibility.json", {"runtime": runtime_identity(), "code_sha256": file_sha(Path(__file__)),
                                         "source_receipt": source["receipt_sha256"], "plan_sha256": digest(plan)})
    (WORK / "worker.log").write_text(f"{datetime.now(timezone.utc).isoformat()} {summary} elapsed_seconds={elapsed:.3f}\n", encoding="utf-8")
    roles = {"questions.jsonl": "questions", "case_results.jsonl": "case_results", "conclusion.json": "results",
             "protocol.json": "protocol", Path(__file__).name: "script", "worker.log": "log", "reproducibility.json": "reproducibility",
             "native-unit-rows.jsonl": "derived", "source-receipt.json": "evidence"}
    manifest = WORK / "artifacts.json"
    save(manifest, {"schema": "research_test_files.v1", "files": [
        {"path": n, "role": role, "retention": "core" if role not in ("derived", "evidence") else "important"}
        for n, role in roles.items()]})
    receipt = client.submit(run, manifest, "completed", "完成已暴露花色发现集的固定 B39 双极语境与负例校准。逐极记录缺测。")
    if not receipt["readback_verified"] or {a["name"]:a["sha256"] for a in receipt["artifacts"]} != {n:file_sha(WORK/n) for n in roles}:
        raise ValueError("Incomplete archive readback")
    print(json.dumps(summary), receipt["receipt_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "execute"])
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    checked_dir(WORK, 128 * 1024**2, operation="B39 花色发现语境校准")
    client = Client(token_file=args.token_file)
    with FileLock(str(WORK / "workspace.lock"), timeout=0):
        (prepare if args.stage == "prepare" else execute)(client)
