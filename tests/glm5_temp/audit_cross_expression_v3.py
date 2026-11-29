"""Read back a completed v3 pilot or separately registered prediction run."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]
from cross_expression_v3 import variants
from cross_expression_v3_predict import result_summary
from deploy.storage_policy import check_write, staging_file
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest, file_sha

OUT = ROOT / "tests/glm5/result/cross_expression_14b_v3"
if "--holdout" in sys.argv[1:]:
    OUT = OUT.with_name(OUT.name + "_holdout")
reg = json.loads((OUT / "desktop-registration.json").read_bytes())
plan = json.loads((OUT / "pilot-plan.json").read_bytes())
receipt = json.loads((OUT / "center-preflight.json").read_bytes())
review = json.loads((OUT.parent / "routine" / reg["id"] / "review.json").read_bytes())
work = Path(review["scratch"])
rows = [json.loads(l) for l in (work / "case_results.jsonl").read_bytes().splitlines()]
reference = [json.loads(l) for l in (OUT / "pilot-questions.jsonl").read_bytes().splitlines()]
assert len(rows) == len(reference) == plan["dataset"]["case_count"]
assert digest(plan) == receipt["plan_sha256"] == reg["plan_sha256"]
by_id = {r["case_id"]: r for r in reference}
assert len(by_id) == len(rows)
assert all({k: r[k] for k in by_id[r["case_id"]]} == by_id[r["case_id"]] for r in rows)

errors, observed, hashes = [], [], {}
for path in sorted(work.glob("*-native-*.npz")):
    with np.load(path, allow_pickle=False) as data:
        case_ids = data["case_ids"].tolist()
        subset = rows[len(observed):len(observed) + len(case_ids)]
        assert case_ids == [r["case_id"] for r in subset]
        assert data["field"].shape == (len(subset), 41, 5120)
        assert data["field"].dtype == np.uint16
        mass = data["mass"]
        assert mass.shape == (len(subset), 40, 40, 8) and np.allclose(mass.sum(-1), 1, rtol=0, atol=5e-6)
        assert data["write"].shape == (len(subset), 3, 8, 5120)
        logits = data["logits"]
        assert logits.argmax(1).tolist() == [r["output"]["top"] for r in subset]
        compare = variants(logits, subset)
        signed = (compare[:, 0] - compare[:, 1]) * np.array([1 if r["gold"] == r["labels"][0] else -1 for r in subset])
        assert signed.tolist() == [r["output"]["margin"] for r in subset]
        if "prediction" in data:
            assert data["prediction"].tolist() == [r["prediction"] for r in subset]
        for i, r in enumerate(subset):
            if not r["edit"]:
                continue
            out = r["output"]["edit"]
            sign = 1 if r["gold"] == r["labels"][0] else -1
            assert bool(data["match"][i]) == out["match"] and data["dose"][i].tolist() == out["dose"]
            edited = data["edited"][i]
            assert (sign * (edited[:, 0] - edited[:, 1])).tolist() == out["margins"]
        observed.extend(case_ids)
        errors.extend(data["error"].ravel().tolist())
    hashes[path.name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
assert len(set(observed)) == len(observed) == len(rows)
conclusion_file = work / "conclusion.json"
if not conclusion_file.is_file():
    # Live collection had closed before the canonical JSON writer encountered a NumPy bool.
    # Reuse the archived scorer and full saved raw errors, changing only JSON scalar conversion.
    log = (work / "output.log").read_text(encoding="utf8", errors="replace")
    assert "--holdout" not in sys.argv[1:] and review["returncode"] == 1
    assert f"Saved {len(rows)}/{len(rows)}" in log and "when serializing dict item 'direct'" in log
    archived = work / "test.py"
    assert file_sha(archived) == plan["entrypoint_sha256"]
    scorer = runpy.run_path(str(archived), run_name="registered_scoring_recovery")
    computed = scorer["summarize"](rows, errors, scorer["identity"]())
    conclusion = json.loads(json.dumps(computed, default=lambda item: item.item(), allow_nan=False))
    conclusion["recovery"] = "Original GPU collection complete; frozen scorer rerun from verified arrays using JSON-native scalars."
    save(conclusion_file, conclusion)
    manifest_file = work / "archive-files.json"
    manifest = json.loads(manifest_file.read_bytes())
    if not any(x["path"] == conclusion_file.name for x in manifest["files"]):
        manifest["files"].append({"path": conclusion_file.name, "role": "results", "retention": "core"})
        save(manifest_file, manifest)
else:
    conclusion = json.loads(conclusion_file.read_bytes())
assert len(rows) == conclusion["views"]
assert np.isclose(np.quantile(errors, .95), conclusion["reconstruction_p95"], rtol=1e-7)
if "--holdout" in sys.argv[1:]:
    discovery = {r["family"] for r in rows if r["split"] == "discovery"}
    confirm = {r["family"] for r in rows if r["split"] == "confirm"}
    assert not discovery.intersection(confirm)
    frozen = json.loads((work / "predictor-freeze.json").read_bytes())
    assert file_sha(work / "frozen-predictor.npz") == frozen["sha256"] and not frozen["confirm_forward_started"]
    assert result_summary(rows, plan["analysis"]["selection"]["scopes"]) == conclusion["results"]
trace = [json.loads(l) for l in (work / "output.log").read_text(encoding="utf8", errors="replace").splitlines()
         if l.startswith('{"stage": "v3_native"')]
assert trace[0]["done"] == 0 and trace[-1]["done"] + 5 == trace[-1]["total"]
audit = {"provenance": conclusion["provenance"], "run_id": reg["id"], "preflight_id": reg["preflight_id"],
         "archive_state": review["archive_state"], "elapsed_seconds": review["elapsed_seconds"],
         "views": len(rows), "verified_shards": hashes, "native_bytes": sum(x["bytes"] for x in hashes.values()),
         "peak_gpu_dedicated_sample_bytes": max(v.get("dedicated_gpu_bytes") or 0 for v in trace),
         "peak_gpu_shared_sample_bytes": max(v.get("shared_gpu_bytes") or 0 for v in trace),
         "package": str(work)}
save(OUT / "conclusion.json", conclusion)
save(OUT / "local-readback.json", audit)
b = (work / "case_results.jsonl").read_bytes()
with staging_file(check_write(OUT / "case_results.jsonl", len(b))) as tmp:
    tmp.write_bytes(b)
print(json.dumps({k: v for k, v in audit.items() if k not in {"verified_shards", "provenance"}}, indent=2))
