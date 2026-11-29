"""Read back completed pilot arrays and verify their case alignment and scoring."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]
from cross_expression_pilot import HEADS, pilot_gate
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

OUT = ROOT / "tests/glm5/result/cross_expression_14b_v1"
REG = json.loads((OUT / "desktop-registration.json").read_bytes())
REVIEW = ROOT / "tests/glm5/result/routine" / REG["id"] / "review.json"
review = json.loads(REVIEW.read_bytes())
work = Path(review["scratch"])
rows = [json.loads(line) for line in (OUT / "pilot-questions.jsonl").read_bytes().splitlines()]
cases = [json.loads(line) for line in (work / "case_results.jsonl").read_bytes().splitlines()]
outcome = json.loads((work / "conclusion.json").read_bytes())
plan = json.loads((OUT / "pilot-plan.json").read_bytes())
assert review["returncode"] == 0 and len(rows) == len(cases) == outcome["views"] == plan["dataset"]["case_count"]
assert [r["case_id"] for r in rows] == [r["case_id"] for r in cases]
assert all({key: case[key] for key in row} == row for row, case in zip(rows, cases, strict=True))
assert pilot_gate(cases) == outcome["strata"]
artifacts = {}
shard_ids = []
errors = []
for filename in sorted(work.glob("pilot-native-*.npz")):
    with np.load(filename, allow_pickle=False) as data:
        ids = data["case_ids"].tolist()
        num = len(ids)
        offset = len(shard_ids)
        assert data["field"].shape == (num, 41, 5120) and data["field"].dtype == np.uint16
        mass = data["mass"]
        assert mass.shape == (num, 40, 40, 6)
        assert np.allclose(mass.sum(-1), 1, rtol=0, atol=5e-6) and np.min(mass) >= 0
        writes = data["write"]
        assert writes.shape == (num, sum(map(len, HEADS.values())), 6, 5120)
        assert np.isfinite(writes).all()
        logits = data["logits"]
        assert logits.shape[0] == num and logits.shape[1] >= 150000 and np.isfinite(logits).all()
        assert logits.argmax(-1).tolist() == [r["output"]["top_token_id"] for r in cases[offset:offset + num]]
        errors.extend(data["replay_error"])
        shard_ids.extend(ids)
    artifacts[filename.name] = {"bytes": filename.stat().st_size, "sha256": file_sha(filename)}
assert shard_ids == [row["case_id"] for row in cases]
assert np.isclose(np.quantile(errors, .95), outcome["replay_error_p95"], rtol=1e-7)
progress = []
for line in (work / "output.log").read_text(encoding="utf-8").splitlines():
    if line.startswith('{"stage": "native_stream"'):
        progress.append(json.loads(line))
assert progress and progress[0]["done_layers"] == 0 and progress[-1]["done_layers"] == 235
summary = {
    "provenance": outcome["provenance"], "run_id": REG["id"], "preflight_id": REG["preflight_id"],
    "readback": "local technical verification", "archive_state": review["archive_state"],
    "cases": len(cases), "forced_correct": sum(row["output"]["forced_correct"] for row in cases),
    "top1_correct": sum(row["output"]["top1_correct"] for row in cases),
    "strata_passed": sum(cell["passed"] for cell in outcome["strata"]),
    "strata_total": len(outcome["strata"]),
    "minimum_both_correct_rate": min(cell["both_forced_correct_rate"] for cell in outcome["strata"]),
    "minimum_paired_direction_rate": min(cell["paired_direction_rate"] for cell in outcome["strata"]),
    "replay_error_p95": outcome["replay_error_p95"], "elapsed_seconds": review["elapsed_seconds"],
    "gpu_dedicated_peak_sampled_bytes": max(p.get("dedicated_gpu_bytes") or 0 for p in progress),
    "gpu_shared_peak_sampled_bytes": max(p.get("shared_gpu_bytes") or 0 for p in progress),
    "native_bytes": sum(item["bytes"] for item in artifacts.values()), "native_files": artifacts,
    "retained_work_directory": str(work),
}
save(OUT / "pilot-readback.json", summary)
for item in ("conclusion.json", "case_results.jsonl"):
    target = OUT / item
    content = (work / item).read_bytes()
    if item == "conclusion.json":
        save(target, json.loads(content))
    else:
        from deploy.storage_policy import check_write, staging_file
        with staging_file(check_write(target, len(content))) as tmp:
            tmp.write_bytes(content)
print(json.dumps({k: v for k, v in summary.items() if k not in {"native_files", "provenance"}}, indent=2))
