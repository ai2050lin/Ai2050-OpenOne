"""Attach a derived same-question replay to a verified C022 production archive."""

import argparse
import json

import numpy as np

from verify_c022_center_online import CENTER, OUT, TOKEN_FILE, Center, check_center
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import file_sha


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def point(position, token_id, layer, index, part, measure, value):
    return {"position": position, "token_id": token_id, "layer": layer, "index": index,
            "part": part, "measure": measure, "value": float(value)}


def replay_goodfire(folder):
    case, = read(folder / "case_results.json")
    questions = read(folder / "questions.json")
    position = case["position"]
    tokens = questions["input_ids"]
    assert questions["case_id"] == case["case_id"] and tokens[position] == case["input_token"]
    with np.load(folder / "reference-fields.npz", allow_pickle=False) as native:
        bits = native["activation_bf16"]
    assert bits.tolist() == case["activation_bf16"]
    values = (bits.astype(np.uint32) << 16).view(np.float32).tolist()
    assert values == case["activation"]
    points = [point(position, tokens[position], 39, i, "mlp", "复算使用的 B39 原生 BF16 激活", value)
              for i, value in zip(case["units"], values, strict=True)]
    missing = ["B39 激活取自原生档案。本次 CUDA 运行重新计算末端读出。"]
    return {**case, "input_ids": tokens}, points, missing


def replay_colour(folder):
    questions = rows(folder / "questions.jsonl")
    cases = read(folder / "case_results.json")
    sites = [row for row in rows(folder / "site-controls.jsonl") if row["mode"] == "unmatched"]
    with np.load(folder / "failed-site-sample.npz", allow_pickle=False) as native:
        endpoints = native["endpoints"]
    assert len(sites) == cases["failure_count"] and len(endpoints) == min(32, len(sites))
    failed_ids = {row["case"] for row in cases["cases"] if not row["passed"]}
    index = next((i for i, q in enumerate(questions) if q["case_id"] in failed_ids), 0)
    case = questions[index]
    tokens = case["input_ids"]
    with np.load(folder / "reference-fields.npz", allow_pickle=False) as native:
        early = native[f"{index}_native_early_fields"][0, 2, :8]
        late = native[f"{index}_native_endpoints"][26, 0, :8]
    early_pos = case["span"][-1]
    late_pos = len(tokens) - 1
    points = []
    for bits, position, layer, measure in (
        (early, early_pos, 20, "物名末位 MLP 写入后的原生 BF16 残差"),
        (late, late_pos, 26, "最后输入位注意力写入后的原生 BF16 残差"),
    ):
        values = (bits.astype(np.uint32) << 16).view(np.float32)
        points.extend(point(position, tokens[position], layer, i, "residual", measure, v)
                      for i, v in enumerate(values))
    missing = ["这里只展示该题 B20、B26 两处各 8 个原值。其他坐标和失败端点保留在私有档案。"]
    return case, points, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("goodfire", "colour-memory"))
    args = parser.parse_args()
    root = OUT / "executed" / args.lane
    folder = root / "retained"
    run_id = read(root / "result.json")["run_id"]
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    check_center(center, "1.0.53")
    archive_path = "/runs/" + run_id
    run = archive.request(archive_path)
    original = archive.request(archive_path + "/receipt?verify=true")
    assert original["archive_state"] == "server_verified" and original["readback_verified"]
    artifacts = {row["name"]: row for row in original["artifacts"]}
    sources = ["questions.json", "case_results.json", "reference-fields.npz"] if args.lane == "goodfire" else [
        "questions.jsonl", "case_results.json", "site-controls.jsonl", "failed-site-sample.npz",
        "reference-fields.npz"]
    assert all(file_sha(folder / name) == artifacts[name]["sha256"] for name in sources)
    case, points, missing = (replay_goodfire if args.lane == "goodfire" else replay_colour)(folder)
    replay = {"schema": "fleet_case_replay.v1", "case_id": case["case_id"], "token_ids": case["input_ids"],
              "points": points, "missing": missing}
    name = "case-replay.json"
    save(folder / name, replay)
    case_name = "replay-case.jsonl"
    (folder / case_name).write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
    entries = [{"name": path, "role": role, "retention": "reuse", "availability": "uploaded",
                **archive.upload(folder / path)}
               for path, role in ((case_name, "case_results"), (name, "derived"))]
    if not all(item["name"] in artifacts for item in entries):
        final = run["final"] | {"artifacts": entries + run["final"]["artifacts"]}
        archive.request(archive_path + "/revisions", {
            "parent_manifest_sha256": original["manifest_sha256"], "final": final})
    receipt = archive.request(archive_path + "/receipt?verify=true")
    assert receipt["readback_verified"] and receipt["archive_state"] == "server_verified"
    assert all(item in receipt["artifacts"] for item in entries)
    original_card = "FT-D2EC6874" if args.lane == "goodfire" else "FT-1CF98742"
    title = ("Goodfire" if args.lane == "goodfire" else "无档案颜色") + " · C022 真实运行同题回放"
    proposal = {"kind": "analysis", "title": title,
                "contract": {"hypothesis": "本次真实 Work Unit 的原题与归档字段可追溯",
                             "prediction": "回放应绑定同题、同一模型快照及归档原值",
                             "pass_criteria": "中心验出档案回执与回放对象且原值可核对",
                             "fail_criteria": "题目身份、快照、原值或回执任一失配",
                             "claim_scope": "engineering", "archive_runs": [run_id]},
                "spec": {"c022_live_run_replay": run_id, "original_review_card": original_card,
                         "work_unit_id": read(root / "result.json")["work_unit_id"]}}
    matches = [row for row in center.request("/api/fleet/tasks?limit=500")["tasks"]
               if row["spec"].get("c022_live_run_replay") == run_id]
    assert len(matches) <= 1
    current = matches[0] if matches else center.request("/api/fleet/tasks", proposal, expected=201)
    assert current["contract"] == proposal["contract"] and current["spec"] == proposal["spec"]
    card_id = current["task_id"]
    card = "/api/fleet/tasks/" + card_id
    current = center.request(card)
    if not any(r["run_id"] == run_id and r["case_id"] == case["case_id"] for r in current["evidence"]):
        current = center.request(card + "/archive", {"run_id": run_id, "receipt_sha": receipt["receipt_sha256"],
                                                     "case_id": case["case_id"], "replay_name": name})
    link = next(r for r in current["evidence"] if r["run_id"] == run_id and r["case_id"] == case["case_id"])
    assert link["receipt_sha"] == receipt["receipt_sha256"]
    center.request(link["replay_url"], public=True, expected=401)
    html = center.request(link["replay_url"], raw=True)
    assert run_id.encode() in html and case["case_id"].encode() in html
    save(folder / "replay-receipt.json", receipt)
    save(root / "private-cards.json", [{"task_id": card_id, "run_id": run_id, "case_id": case["case_id"],
             "bound_receipt_sha256": receipt["receipt_sha256"], "replay_url": link["replay_url"],
             "model_snapshot": run["plan"]["acquisition"]["model_snapshot"], "token_ids": case["input_ids"],
             "raw_points": points, "missing": missing, "title": "C022 同题复核"}])
    print(f"{args.lane} 新运行回放已绑定：{len(case['input_ids'])} 个 token，{len(points)} 个原值")


if __name__ == "__main__":
    main()
