"""Re-read one registered pilot batch by native address and check historical feature-card identities."""
from datetime import datetime, timezone
from collections import defaultdict
import json
import statistics

import numpy as np

from qwen14_parity_b39_flower import BATCHES, OUT, RAW, ROOT, SNAPSHOT, SOURCE, WORK
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha


def read(path):
    return json.loads(path.read_bytes())


def rows(name):
    return [json.loads(line) for line in (WORK / name).read_bytes().splitlines()]


def historical_cards():
    data = read(OUT / "historical-fields.private.json")
    history = read(WORK / "history.private.json")["history"]
    cards = []
    references = []
    for item in history.values():
        parent = next(p for p in data["parents"] if p in item["counter"])
        record = data["parents"][parent]
        path = ROOT / record["local_manifest"]
        assert file_sha(path) == record["manifest_sha256"]
        meta = read(path)
        assert meta["model_snapshot"] == SNAPSHOT and meta["run_id"] == parent
        files = {row["path"]: row for row in meta["files"]}
        sel = path.with_name("intervention-selection.json")
        assert file_sha(sel) == files[sel.name]["sha256"]
        chosen = {(r["block"], r["unit"]) for r in read(sel)["units"]}
        references.append({"history_id": item["id"], "history_phase": item["phase"], "history_phase_sha256": item["phase_sha256"],
                           "linked_runs": item["runs"], "manifest": record["local_manifest"], "manifest_sha256": file_sha(path),
                           "historical_run": parent, "selected_intervention_addresses": sorted(chosen)})
        for name, entry in files.items():
            if not name.startswith("example-B") or not name.endswith(".json") or name.endswith("-all-relations.json"):
                continue
            f = path.with_name(name)
            assert file_sha(f) == entry["sha256"]
            card = read(f)
            assert card["original_run_id"] == parent and card["model_snapshot"] == SNAPSHOT
            assert card["schema"] == "qwen14_native_feature_card.v2" and (card["block"], card["unit"]) in chosen
            assert not card["semantic_confirmed"] and not card["candidate_context_cues"]["semantic_confirmed"]
            cards.append({"block": card["block"], "unit": card["unit"], "path": f.relative_to(ROOT).as_posix(),
                          "sha256": entry["sha256"], "source_run": parent, "evidence_level": card["evidence_level"],
                          "limitations": card["limits"], "pole_specific": False, "eligible_for_deep_pole_count": False})
    return {"historical_references": references, "exported_example_unit_cards": cards}


def main():
    checked_dir(WORK, 4 * 1024**2, operation="归档语境与历史示例卡逐项回读")
    ack = read(WORK / "server-receipt.json")
    plan = read(WORK / "protocol.json")
    assert ack["archive_state"] == "server_verified" and ack["readback_verified"] and ack["plan_sha256"] == digest(plan)
    assert all(file_sha(WORK / a["name"]) == a["sha256"] for a in ack["artifacts"])
    qs = {q["case_id"]: q for q in rows("questions.jsonl")}
    evidence = rows("native-unit-rows.jsonl")
    measured = {r["case_id"]: r for r in evidence}
    units = plan["analysis"]["selection"]["units"]
    native_checks = 0
    source_hashes = plan["analysis"]["selection"]["source_artifacts_sha256"]
    for name in BATCHES:
        assert file_sha(RAW / name) == source_hashes[name]
        with np.load(RAW / name, allow_pickle=False) as data:
            ids = data["ids"].tolist()
            for key in ("g", "u", "a"):
                expected_bits = data[key][:, units]
                exported = np.array([measured[i][key] for i in ids], dtype=np.float32)
                assert np.array_equal(exported.view(np.uint32), expected_bits.astype(np.uint32) << 16)
                native_checks += exported.size
    assert len(qs) == len(measured) == 196 and native_checks == 5880
    records = rows("case_results.jsonl")
    pilot = read(OUT / "pilot-addresses.json")
    assert {(r["unit"], r["pole"]) for r in records} == {(r["unit"], r["pole"]) for r in pilot["rows"] if r["block"] == 39}
    assert len(records) == 20 and {r["run_id"] for r in records} == {ack["run_id"]}
    pair_checks = candidate_checks = 0
    for r in records:
        assert r["snapshot"] == SNAPSHOT and r["block"] == 39 and r["source_run"] == SOURCE and r["accepted_label"] is None
        s = 1 if r["pole"] == "positive" else -1
        col = units.index(r["unit"])
        abs_values = [abs(v["a"][col]) for v in evidence]
        signed = [s*v["a"][col] for v in evidence]
        threshold = float(np.quantile(signed, .97))
        assert r["signed_positive_rows"] == sum(x > 0 for x in signed)
        assert abs(r["signed_tail_p97"] - threshold) < 1e-6
        claimed = []
        for pair in r["pairs"]:
            for kind, ex in pair.items():
                if ex is None:
                    assert kind == "control"
                    continue
                q = qs[ex["case_id"]]
                truth = measured[ex["case_id"]]
                assert q["stage"] == "discovery" and ex["position"] == len(q["input_ids"])-1
                assert ex["window_ids"] == q["input_ids"][-32:] and ex["last_token"] == q["input_ids"][-1]
                assert ex["family_id"] == q["family_id"] and ex["frame"] == q["frame"] and ex["prompt"] == q["prompt"]
                assert ex["prefix_ids_sha256"] == digest(q["input_ids"]) and truth["unit_order"] == units
                assert ex["activation"] == {key: truth[key][col] for key in ("g", "u", "a")}
                claimed.append(ex["family_id"])
            support, control = pair["support"], pair["control"]
            value = s*support["activation"]["a"]
            assert value > 0 and value + 1e-6 >= threshold
            if control:
                for key in ("frame", "last_token", "position"):
                    assert control[key] == support[key]
                assert abs(control["activation"]["a"]) <= statistics.median(abs_values)
                assert abs(control["activation"]["a"]) < abs(support["activation"]["a"])
                pair_checks += 1
        assert len(claimed) == len(set(claimed)) and len(r["pairs"]) == r["support_count"]
        assert sum(p["control"] is not None for p in r["pairs"]) == r["matched_pairs"]
        fmeans = defaultdict(lambda: [[], []])
        for v in evidence:
            fmeans[v["family_id"]][v["frame"]].append(s*v["a"][col])
        contrasts = []
        for desc in r["wording_contrasts"]:
            f = desc["favoured_frame"]
            per_family = [(family, statistics.mean(fr[f]), statistics.mean(fr[1-f])) for family, fr in fmeans.items()]
            agree = {k for k, a, b in per_family if a > b and a > 0}
            median_diff = statistics.median(a-b for _,a,b in per_family)
            spread = np.quantile(signed, .75) - np.quantile(signed, .25)
            predicted = len(agree) >= 37 and median_diff > 0 and median_diff >= spread/2 and r["matched_pairs"] >= 3
            assert len(agree) == desc["direction_and_sign_agree"] and set(fmeans)-agree == set(desc["exceptions"])
            assert desc["candidate_gate_passed"] == predicted
            contrasts.append(predicted)
        assert any(contrasts) == bool(r["candidate_description"])
        candidate_checks += int(any(contrasts))
    summary = read(WORK / "conclusion.json")
    assert summary["matched_pairs"] == pair_checks and summary["exploratory_wording_candidates"] == candidate_checks
    audit = {**historical_cards(), "checked_utc": datetime.now(timezone.utc).isoformat(), "run": ack["run_id"],
             "receipt_sha256": ack["receipt_sha256"], "native_values_checked": native_checks, "archive_objects_checked": len(ack["artifacts"]),
             "verified_matched_pairs": pair_checks, "within_corpus_candidates_reproduced": candidate_checks,
             "distinct_poles": len(records), "scope": "Local engineering readback of an existing run. No independent scientific replication."}
    save(WORK / "verification.json", audit)
    print(native_checks, pair_checks, candidate_checks, len(audit["exported_example_unit_cards"]), flush=True)


if __name__ == "__main__":
    main()
