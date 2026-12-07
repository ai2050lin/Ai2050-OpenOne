"""Extract the display fields of the frozen 14B B36 intervention archive."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import check_write

SOURCE = ROOT / "tests/glm5/result/b36_composition14_20261113_v3"
TARGET = ROOT / "deploy/workspace_data/qwen14-b36-cross-layer-v1.json"
RUN = "B36-COMPOSITION14-20261113-v3"
SNAPSHOT = "1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce"


def export():
    sources = {}

    def read(name):
        data = (SOURCE / name).read_bytes()
        sources[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    graph = read("mechanism-graph.json")
    selection = read("selection.json")
    confirm = read("confirm-tail-report.json")
    format_control = read("format-tail-report.json")
    if (graph["run_id"], graph["model_snapshot"]) != (RUN, SNAPSHOT):
        raise ValueError("Wrong model snapshot or archived run")
    for name in ("selection.json", "confirm-tail-report.json", "format-tail-report.json"):
        if sources[name] != graph["evidence"][name]:
            raise ValueError(f"Frozen evidence hash mismatch: {name}")

    def key(row):
        return (row["branch"], row["depth"], row["mode"])

    def project(doc):
        matched = {key(row): row for row in doc["primary_matched"]}
        cases = []
        for branch, depth, mode in graph["admitted_strata"]:
            identity = (branch, depth, mode)
            output = {r["arm"]: {"delta": r["margin"]["mean"], "ci": r["margin"]["ci"],
                                  "kl": r["KL"], "accuracy": r["strict_accuracy"]}
                      for r in doc["summaries"] if key(r) == identity}
            prediction = {str(r["dose"]): {"root_rms": r["rms_actual_standardized"],
                                           "root_ratio": r["ratios"]["zero"]["ratio"],
                                           "hidden_ratio": r["hidden_ratios"]["zero"]["ratio"],
                                           "passed": r["passed"]}
                          for r in doc["counterfactual_prediction"] if key(r) == identity}
            if set(prediction) != {"0", "2"} or not {"zero", "double", "restore", "baseline",
                                                    "matched_zero", "zero_restore_roots"} <= output.keys():
                raise ValueError(f"Incomplete archived stratum: {identity}")
            controls = {r["arm"]: {"value": r["margin_recovery"]["mean"], "ci": r["margin_recovery"]["ci"]}
                        for r in doc["path_clamps"] if key(r) == identity}
            primary = matched[identity]
            cases.append({"branch": branch, "depth": depth, "mode": mode,
                          "families": primary["stats"]["n_families"], "matched": primary["passed"],
                          "output": output, "prediction": prediction, "controls": controls})
        return cases

    data = {
        "schema": "workspace_cross_layer_replay.v1",
        "run": RUN,
        "snapshot": SNAPSHOT,
        "sources": sources,
        "source_block": 36,
        "target_block": 39,
        "units": selection["group"],
        "roots": selection["roots"],
        "splits": {"ABC": project(confirm), "XYZ": project(format_control)},
    }
    raw = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    check_write(TARGET, len(raw), operation="导出 14B 跨层归档").write_bytes(raw)
    print(f"{TARGET}: {len(raw)} bytes")


if __name__ == "__main__":
    export()
