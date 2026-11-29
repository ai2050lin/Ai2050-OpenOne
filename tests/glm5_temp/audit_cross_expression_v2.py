"""Read back v2 NPZ files and summarize the frozen diagnostic strata."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]
from cross_expression_v2 import ARMS, candidate_logits_from_np
from deploy.storage_policy import check_write, staging_file
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

OUT = ROOT / "tests/glm5/result/cross_expression_14b_v2"
registration = json.loads((OUT / "desktop-registration.json").read_bytes())
review = json.loads((OUT.parent / "routine" / registration["id"] / "review.json").read_bytes())
work = Path(review["scratch"])
summary = json.loads((work / "conclusion.json").read_bytes())
cases = [json.loads(line) for line in (work / "case_results.jsonl").read_bytes().splitlines()]
questions = [json.loads(line) for line in (OUT / "pilot-questions.jsonl").read_bytes().splitlines()]
assert review["returncode"] == 0 and len(cases) == len(questions) == summary["cases"] == 768
for question, case in zip(questions, cases, strict=True):
    assert question == {k: case[k] for k in question}

seen, sha, replay_err = [], {}, []
for part in sorted(work.glob("v2-native-*.npz")):
    with np.load(part, allow_pickle=False) as shard:
        ids = shard["case_ids"].tolist()
        group = cases[len(seen):len(seen) + len(ids)]
        assert ids == [r["case_id"] for r in group]
        assert shard["field"].shape == (len(ids), 41, 5120) and shard["field"].dtype == np.uint16
        mass = shard["mass"]
        assert mass.shape == (len(ids), 40, 40, 6) and np.allclose(mass.sum(-1), 1, rtol=0, atol=5e-6)
        assert shard["write"].shape == (len(ids), 6, 6, 5120)
        logits = shard["logits"]
        assert logits.argmax(-1).tolist() == [r["output"]["top"] for r in group]
        assert np.isfinite(shard["write"]).all() and np.isfinite(logits).all()
        candidates = candidate_logits_from_np(logits, group)
        assert np.array_equal(candidates[:, 0] - candidates[:, 1], [r["output"]["first_symbol_margin"] for r in group])
        replay_err.extend(shard["replay_error"].ravel())
        seen.extend(ids)
    sha[part.name] = {"bytes": part.stat().st_size, "sha256": file_sha(part)}
assert len(seen) == len(cases) and len(set(seen)) == len(cases)
assert np.isclose(np.quantile(replay_err, .95), summary["selected_head_reconstruction_p95"])

lookup = {(r["family"], *r["factors"]): r for r in cases}
cue_pairs = defaultdict(list)
rotation = defaultdict(list)
direction_fail = []
for row in cases:
    frame, cue, swap, mapping = row["factors"]
    out = row["output"]
    if swap == 0:
        other = lookup[(row["family"], frame, cue, 1, mapping)]
        margin = [out["gold_margin"], other["output"]["gold_margin"]]
        cue_pairs[cue].append((min(margin) > 0, sum(margin) > 0))
        if sum(margin) > 0 and min(margin) <= 0:
            direction_fail.extend(r for r in (row, other) if not r["output"]["forced_correct"])
    if mapping == 0:
        alt = lookup[(row["family"], frame, cue, swap, 1)]
        raw0, raw1 = out["first_symbol_margin"], alt["output"]["first_symbol_margin"]
        # Correct signal is the map-odd component oriented toward the true box.
        box_effect = (raw0 - raw1) / 2 * (1 if row["gold"] == row["alphabet"][0] else -1)
        fixed_symbol = (raw0 + raw1) / 2
        rotation[cue].append((box_effect > 0, box_effect > abs(fixed_symbol),
                              0 < box_effect <= abs(fixed_symbol)))

edit_subset, dose_excluded = [], []
for row in direction_fail:
    out = row["output"]
    edit = out.get("edit")
    if edit is None or not edit["native_match"]:
        continue
    dose = np.array(edit["dose"])
    if dose[1] <= .01 or not np.all((.9 <= dose[2:4] / dose[1]) & (dose[2:4] / dose[1] <= 1.1)):
        dose_excluded.append(row)
        continue
    edit_subset.append(row)

progress = [json.loads(line) for line in (work / "output.log").read_text(encoding="utf-8").splitlines()
            if line.startswith('{"stage": "v2_native"')]
assert progress[0]["done"] == 0 and progress[-1]["done"] == 235
s = {
    "provenance": summary["provenance"], "run_id": registration["id"], "preflight_id": registration["preflight_id"],
    "archive_state": review["archive_state"], "elapsed_seconds": review["elapsed_seconds"],
    "peak_observed_dedicated_bytes": max(p.get("dedicated_gpu_bytes") or 0 for p in progress),
    "peak_observed_shared_bytes": max(p.get("shared_gpu_bytes") or 0 for p in progress),
    "cases": len(cases), "cue_strata": {cue: {"pairs": len(v), "both": int(np.sum(v, axis=0)[0]),
                                            "direction": int(np.sum(v, axis=0)[1])} for cue, v in cue_pairs.items()},
    "rotation_strata": {cue: {"pairs": len(v), "aligned_box_component_positive": int(np.sum(v, axis=0)[0]),
                             "both_correct": int(np.sum(v, axis=0)[1]),
                             "positive_box_component_but_offset_at_least_as_large": int(np.sum(v, axis=0)[2])}
                        for cue, v in rotation.items()},
    "direction_correct_errors": len(direction_fail),
    "direction_correct_errors_target_mass_gt_rival": sum(r["output"]["target_rival_mass"][0] > r["output"]["target_rival_mass"][1]
                                                        for r in direction_fail),
    "error_diagnostic": {"eligible_errors": len(edit_subset), "family_count": len({r["family"] for r in edit_subset}),
                         "arms": ARMS,
                         "rescued": {arm: sum(r["output"]["edit"]["gold_margins"][i] > 0 for r in edit_subset)
                                     for i, arm in enumerate(ARMS)}},
    "dose_excluded_diagnostic": {"cases": len(dose_excluded),
                                 "target_did_not_outweigh_rival": sum(r["output"]["target_rival_mass"][0] <= r["output"]["target_rival_mass"][1]
                                                                      for r in dose_excluded),
                                 "route_only_positive_margin_descriptive": sum(r["output"]["edit"]["gold_margins"][1] > 0
                                                                               for r in dose_excluded)},
    "native_bytes": sum(item["bytes"] for item in sha.values()), "shards": sha, "package": str(work),
}
if direction_fail:
    row = direction_fail[0]
    other = lookup[(row["family"], row["factors"][0], row["factors"][1], 1 - row["factors"][2], row["factors"][3])]
    s["example"] = [{k: r[k] for k in ("case_id", "gold", "target_source", "output")} for r in (row, other)]
save(OUT / "pilot-readback.json", s)
save(OUT / "conclusion.json", summary)
data = (work / "case_results.jsonl").read_bytes()
with staging_file(check_write(OUT / "case_results.jsonl", len(data))) as tmp:
    tmp.write_bytes(data)
print(json.dumps({k: v for k, v in s.items() if k not in {"provenance", "shards", "example"}}, indent=2))
