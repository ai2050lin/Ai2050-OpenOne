"""Review C022 real artifacts against the exact queue, frozen design and raw fields."""

import argparse
import base64
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from zoneinfo import ZoneInfo

import numpy as np

from verify_c022_center_online import CENTER, OUT, ROOT, TOKEN_FILE, Center, check_center
from deploy.node_agent import pack_blob
from deploy.test_archive_client import Client, save
from object_colour_route_dose import bf16, widen
from shared.dist_protocol.test_archive import digest, file_sha


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def audit_goodfire(folder, corpus, questions):
    case, = read(folder / "case_results.json")
    assert case["case_id"] == corpus["open_case_ids"][0] == questions["case_id"]
    old_dir = ROOT / "tests/gpt5/result/colour_word_communities_v1"
    original = next(row for row in rows(old_dir / "case_results.jsonl") if row["case_id"] == case["case_id"])
    assert original["split"] == "discovery" and original["input_ids"] == questions["input_ids"]
    assert case["position"] == original["position"] and case["units"] == corpus["native_units"]
    assert questions["input_ids"][case["position"]] == original["input_token"] == case["input_token"]
    with np.load(folder / "reference-fields.npz", allow_pickle=False) as new, np.load(
            old_dir / "discovery-fields.npz", allow_pickle=False) as prior:
        index = original["row"]
        bits = new["activation_bf16"]
        assert prior["ids"][index] == case["case_id"]
        assert np.array_equal(bits, prior["a"][index, case["units"]])
        assert np.array_equal(new["residual_bf16"], prior["y"][index])
        assert bits.tolist() == case["activation_bf16"] and widen(bits).tolist() == case["activation"]
    assert case["logits_finite"] is True and case["native_first_rank"] == 1
    assert case["readout_first_id"] == case["native_first_id"] == original["top_id"]
    assert case["tied_first_count"] == 1
    return {"cases": 1, "units_bf16_exact": 8, "residual_words": 5120, "rank": 1,
            "full_logits_retained": False, "rank_source": "recorded CUDA readout with signed result"}


def raw_check(endpoint, site):
    p, b, s = widen(endpoint).astype(np.float64)
    a, control = b - p, s - p
    dose, given = np.linalg.norm(a), np.linalg.norm(control)
    assert dose > 0 and given > 0
    ratio, cosine = given / dose, float(np.dot(a, control) / (dose * given))
    assert math.isclose(ratio, site["ratio"], abs_tol=2e-5)
    assert math.isclose(cosine, site["cosine"], abs_tol=2e-5)


def audit_colour(folder, corpus, questions):
    results = read(folder / "case_results.json")
    assert [row["case_id"] for row in questions] == corpus["open_case_ids"]
    assert [row["case"] for row in results["cases"]] == corpus["open_case_ids"]
    assert set(results["sentinels"]) == set(corpus["sentinels"])
    assert all(v is True for v in results["sentinels"].values())
    assert all(row["passed"] and not row["failed"] and not row["unmatched_sites"]
               and all(v is not False for v in row["checks"].values()) for row in results["cases"])
    sites = rows(folder / "site-controls.jsonl")
    by_site = {(s["case_id"], s["arm"], s["layer"], s["position"], s["boundary"]): s for s in sites}
    assert len(by_site) == len(sites) == 15376 and results["failure_count"] == 0
    assert results["private_full_failure_sha256"] == file_sha(folder / "all-failed-sites.npz")
    for name in ("failed-site-sample.npz", "all-failed-sites.npz"):
        with np.load(folder / name, allow_pickle=False) as failure:
            assert failure["endpoints"].shape == (0, 3, 5120)
    for site in sites:
        assert site["mode"] in ("reflection", "rotation") and abs(site["cosine"]) <= .10
        assert site["intended_cosine"] >= .95
        if site["mode"] == "reflection":
            assert site["ratio"] == 1. and site["reflection_status"] == "witness"
    raw_n = 0
    with np.load(folder / "reference-fields.npz", allow_pickle=False) as archive:
        for index, case in enumerate(questions):
            native_case = case["case_id"]
            origin, write, summed, donor, replacement, sham = archive[f"{index}_native_early_fields"][0]
            assert np.array_equal(bf16(widen(origin) + widen(write)), summed)
            assert np.array_equal(bf16(widen(origin) + widen(donor)), replacement)
            raw_check(np.stack((summed, replacement, sham)),
                      by_site[(native_case, "native", 20, case["span"][-1], "mlp_write")])
            raw_n += 1
            for arm in ("native", "early"):
                endpoints = archive[f"{index}_{arm}_endpoints"]
                assert endpoints.shape == (40, 3, 5120)
                for layer, endpoint in enumerate(endpoints):
                    raw_check(endpoint, by_site[(native_case, arm, layer, len(case["input_ids"]) - 1, "post_attention")])
                    raw_n += 1
    return {"cases": 8, "sentinels": 2, "recorded_positions": len(sites), "raw_dose_recomputed": raw_n,
            "controls": dict(Counter(s["mode"] for s in sites)), "unmatched": results["failure_count"]}


def inspect_lane(center, archive, subject, auto):
    lane = subject["lane"]
    sha = subject["result_sha"]
    folder = OUT / "executed" / lane / "retained"
    registered = read(folder / "work-unit.json")
    plan = read(folder / "protocol.json")
    template = read(OUT.parent / lane / "template-registration.json")
    live_run = archive.request("/runs/" + subject["run_id"])
    receipt = archive.request("/runs/" + subject["run_id"] + "/receipt?verify=true")
    assert receipt["archive_state"] == "server_verified" and receipt["readback_verified"]
    assert live_run["state"] == "completed" and live_run["plan"] == plan
    assert receipt["plan_sha256"] == digest(plan) and receipt["receipt_sha256"] == subject["archive_receipt_sha256"]
    for item in receipt["artifacts"]:
        assert (folder / item["name"]).stat().st_size == item["size"] and file_sha(folder / item["name"]) == item["sha256"]
    raw = center.request("/api/results/" + sha)
    stamp = raw["summary"]["_research_work_unit"]
    assert raw["node_id"] == "NODE-9391" and raw["kind"] == "real"
    assert all(stamp[k] == registered[k] for k in stamp)
    assert raw["tm_id"] == registered["tm_id"] and raw["design_sha"] == registered["template_design_sha"]
    assert raw["model_rev"] == plan["acquisition"]["model_snapshot"] and raw["summary"]["calibration_passed"] is True
    assert raw["summary"]["run_id"] == live_run["id"]
    manifest = raw["summary"]["_manifest"]
    real_files = {item["path"]: base64.b64decode(raw["files"][item["path"]], validate=True) for item in manifest}
    assert set(real_files) == set(template["corpus"]["required_artifacts"])
    assert hashlib.sha256(pack_blob(real_files)).hexdigest() == sha
    assert all((folder / name).read_bytes() == blob for name, blob in real_files.items())
    center.request("/api/results/" + sha, public=True, expected=404)
    assert auto["kind"] == "real" and auto["node_id"] == "NODE-9391"
    assert auto["auto_verdict"] in ("pass", "warn") and auto["status"] in ("pending", "passed")
    assert all(x["status"] != "fail" for x in auto["checks"])
    questions = read(folder / "questions.json") if lane == "goodfire" else rows(folder / "questions.jsonl")
    metrics = (audit_goodfire if lane == "goodfire" else audit_colour)(folder, template["corpus"], questions)
    return {"lane": lane, "work_unit_id": registered["work_unit_id"], "result_sha": sha,
            "archive_receipt_sha256": receipt["receipt_sha256"], "metrics": metrics,
            "replay_card_id": subject["replay_card_id"], "archive_artifacts": len(receipt["artifacts"]),
            "automatic_checks": auto["checks"], "scope": "C022 已见发现题执行产物技术审计"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    check_center(center, "1.0.53")
    subjects = read(OUT / "completed-discovery-readback.json")["records"]
    queue = {r["sha"]: r for r in center.request("/api/audit/queue?status=all&limit=500")["items"]}
    result = [inspect_lane(center, archive, row, queue[row["result_sha"]]) for row in subjects]
    save(OUT / "c022-audit-review.json", {"recorded_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                                         "checks": result})
    if args.record:
        for row in result:
            sha = row["result_sha"]
            if queue[sha]["status"] == "pending":
                note = "C022 已见发现题技术审计。核对冻结设计、可信节点、结果字节、私有回执与原生字段。"
                if row["lane"] == "goodfire":
                    note += "八个单元和末残差与原归档逐位一致。首词排名取自签准 CUDA 运行，未保留全词表 logits。"
                else:
                    note += "八题、两哨兵通过。全位点核对记录，648 个原生端点重算剂量与夹角。"
                note += "审计范围限于技术复核。独立锁箱、跨族推广和因果裁决另验。"
                center.request("/api/audit/" + sha, {"status": "passed", "reviewer": "Codex C022 技术审计", "note": note})
            fact = center.request("/api/fleet/results/" + sha + "/fact")
            assert fact["audit_status"] == "passed" and fact["result_present"]
            center.request("/api/results/" + sha, public=True, expected=404)
            row["online_audit_status"] = "passed"
        assert center.request("/api/fleet/state", public=True)["external_participation"] is False
        save(OUT / "c022-audit-receipt.json", {"external_participation": False, "checks": result})
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
