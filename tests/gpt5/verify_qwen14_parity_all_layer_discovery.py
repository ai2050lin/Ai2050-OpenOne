"""Independently check the all-layer records archive without opening new materials."""
import json
from collections import defaultdict

import numpy as np

from qwen14_parity_all_layer_discovery import RAW, SHARDS, WORK, pilot, read
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha


def verify():
    receipt = read(WORK / "server-receipt.json")
    archived = {artifact["name"]: artifact["sha256"] for artifact in receipt["artifacts"]}
    if not receipt["readback_verified"] or any(file_sha(WORK / name) != sha for name, sha in archived.items()):
        raise ValueError("Archive receipt does not match retained files")
    roster, units, pilot_sha = pilot()
    questions = read(WORK / "questions.json")
    rows = [json.loads(line) for line in (WORK / "case_results.jsonl").read_bytes().splitlines()]
    if [{key: row[key] for key in address} for row, address in zip(rows, roster, strict=True)] != roster:
        raise ValueError("Exact frozen roster differs")
    question_idx = {question["id"]: i for i, question in enumerate(questions)}
    grouped = defaultdict(list)
    for index, question in enumerate(questions):
        grouped[question["family"], question["label_swap"], question["position_swap"]].append(index)
    comparable = defaultdict(list)
    for (family, _, _), indices in grouped.items():
        positions = {(len(questions[i]["tokens"]), questions[i]["tokens"][-1]) for i in indices}
        if len(positions) == 1:
            comparable[family].append(sorted(indices, key=lambda i: questions[i]["rule"]))
    with np.load(WORK / "pilot-a.npz", allow_pickle=False) as saved:
        bits = saved["a"]
        if list(saved["case_ids"]) != list(question_idx) or saved["units"].tolist() != units:
            raise ValueError("Pilot array coordinate order differs")
    for shard, filename in enumerate(SHARDS):
        with np.load(RAW / filename, allow_pickle=False) as native:
            field = native["mlp_units_bf16"]
        for layer, layer_units in enumerate(units):
            if not np.array_equal(bits[96*shard:96*(shard + 1), layer], field[:, layer][:, layer_units]):
                raise ValueError(f"Original BF16 differs for {filename}, B{layer}")
        print(f"Verified {shard + 1}/{len(SHARDS)} source shards", flush=True)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    summary = read(WORK / "conclusion.json")
    if (summary["rule_matched_families"], summary["matched_rule_triplets"]) != (
        len(comparable), sum(map(len, comparable.values()))
    ):
        raise ValueError("Length and token matched groups differ")
    supports = pairs = candidates = 0
    for row in rows:
        layer, unit, pole = row["block"], row["unit"], row["pole"]
        column = values[:, layer, units[layer].index(unit)]
        sign = 1 if pole == "positive" else -1
        weak = float(np.median(abs(column)))
        threshold = float(np.quantile(sign * column, .97))
        used = set()
        matched = 0
        for pair in row["pairs"]:
            support, control = pair["support"], pair["control"]
            for entry in (support, control):
                if entry is None:
                    continue
                idx = question_idx[entry["case_id"]]
                question = questions[idx]
                actual = (question["family"], question["rule"], len(question["tokens"]) - 1,
                          question["tokens"][-1], float(column[idx]), digest(question["tokens"]),
                          SHARDS[idx // 96], idx % 96)
                recorded = tuple(entry[k] for k in ["family", "rule", "position", "last_token", "a", "prefix_sha256",
                                                     "native_shard", "native_row"])
                if actual != recorded or entry["family"] in used:
                    raise ValueError("Example lineage or independent family differs")
                used.add(entry["family"])
            if sign * support["a"] < threshold or sign * support["a"] <= 0:
                raise ValueError("Support does not pass amplitude rule")
            if control is not None:
                matched += 1
                if any(control[k] != support[k] for k in ("rule", "position", "last_token")):
                    raise ValueError("Matched control rule or position differs")
                if abs(control["a"]) > weak or abs(control["a"]) >= abs(support["a"]):
                    raise ValueError("Matched control does not pass amplitude rule")
        if matched != row["matching_controls"] or row["accepted_label"] is not None or row["g_and_u"] is not None:
            raise ValueError("Record promotes discovery or miscounts matched controls")
        family_ids = sorted(comparable)
        means = np.array([np.mean(sign * column[comparable[family]], axis=0) for family in family_ids])
        iqr = float(np.quantile(column, .75) - np.quantile(column, .25))
        if len(row["rule_contrasts"]) != (3 if family_ids else 0):
            raise ValueError("Missing rule results")
        for contrast in row["rule_contrasts"]:
            rule = contrast["rule"]
            gaps = means[:, rule] - np.max(np.delete(means, rule, axis=1), axis=1)
            contrary = [family for i, family in enumerate(family_ids) if means[i, rule] <= 0 or gaps[i] <= 0]
            median = float(np.median(gaps))
            supporters = len(family_ids) - len(contrary)
            passed = len(family_ids) >= 96 and 10 * supporters >= 9 * len(family_ids) and matched >= 3
            if (supporters, contrary, median, passed and median > 0 and median >= iqr / 2) != (
                contrast["favoured_families"], contrast["counterexample_families"],
                contrast["median_advantage"], contrast["passes"]
            ):
                raise ValueError("Rule contrast does not reproduce")
        if (row["candidate_description"] is not None) != any(entry["passes"] for entry in row["rule_contrasts"]):
            raise ValueError("Candidate does not correspond to screening threshold")
        supports += len(row["pairs"])
        pairs += matched
        candidates += row["candidate_description"] is not None
    if (supports, pairs, candidates) != (summary["supports"], summary["matched_controls"],
                                         summary["exploratory_rule_candidates"]):
        raise ValueError("Reported counts differ")
    result = {"receipt_sha256": receipt["receipt_sha256"], "artifacts_verified": len(archived),
              "pilot_sha256": pilot_sha, "poles_verified": len(rows), "bf16_values_verified": int(bits.size),
              "supports_verified": supports, "controls_verified": pairs, "candidate_flags_verified": candidates}
    save(WORK / "verification.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    verify()
