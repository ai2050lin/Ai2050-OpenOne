"""Freeze the desktop environment and obtain discovery deduplication receipts."""

import csv
import hashlib
from importlib.metadata import version
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from verify_c022_center_online import CENTER, OUT, ROOT, TOKEN_FILE, Center, check_center, write
from deploy.test_archive_client import Client, save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


def read(path):
    return json.loads(path.read_bytes())


def prepare(folder, lane, node, model_sha, center, archive, proposal):
    plan = read(folder / "archive-plan.pending-node.json")
    template = read(folder / "template-registration.json")
    corpus = template["corpus"]
    model_path = ROOT / "models/hf/Qwen3-14B"
    if model_sha != plan["acquisition"]["model_snapshot"] or (
            file_sha(model_path / "tokenizer.json") != plan["acquisition"]["tokenizer_sha256"]):
        raise ValueError("刚核对的本机模型快照或 tokenizer 与冻结计划不同")
    if any(file_sha(ROOT / name) != sha for name, sha in corpus["source_sha256"].items()):
        raise ValueError("批准后有发现题或运行器文件变化")
    if hashlib.sha256(template["runner"].encode()).hexdigest() not in corpus["source_sha256"].values():
        raise ValueError("模板运行器版本与发现题清单不一致")
    registered = center.request("/api/templates/" + template["tm_id"])
    assert registered["design_sha"] == plan["analysis"]["selection"]["template_design_sha"]
    task = center.request("/api/fleet/tasks/" + proposal["task_id"])
    assert task["status"] == "proposed" and task["work_unit"] is None
    binding = task["work_unit_supplement"]["spec"]["work_unit"]
    assert binding["work_unit_id"] == proposal["frozen_work_unit_id"]
    assert binding["contract_sha256"] == plan["analysis"]["selection"]["contract_sha256"]
    gpu_rows = list(csv.reader(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
        text=True).splitlines(), skipinitialspace=True))
    if len(gpu_rows) != 1:
        raise ValueError("此准备入口要求单 GPU 桌面")
    name, driver, mib = gpu_rows[0]
    environment = {
        "node_id": node, "backend": "cuda", "precision": "bf16",
        "placement": "one device, layer streaming when required",
        "python": platform.python_version(), "system": platform.platform(),
        "gpu": name, "driver": driver, "vram_mib": int(mib),
        "packages": {p: version(p) for p in ("torch", "numpy", "safetensors", "transformers", "scipy")},
        "model_snapshot": model_sha, "tokenizer_sha256": plan["acquisition"]["tokenizer_sha256"],
    }
    plan["acquisition"]["environment_sha256"] = digest(environment)
    plan["analysis"]["selection"]["work_unit_id"] = binding["work_unit_id"]
    validate_plan(plan)
    receipt_dir = checked_dir(OUT / lane, corpus["peak_disk_bytes"], operation="C022 运行盘与正式查重")
    receipt_path = receipt_dir / "preflight.json"
    receipt = read(receipt_path) if receipt_path.exists() else None
    if receipt is not None and receipt.get("plan_sha256") != digest(plan):
        raise ValueError("已有查重回执与实际冻结方案不同，需检查环境变动")
    save(receipt_dir / "environment.json", environment)
    save(receipt_dir / "plan.json", plan)
    if receipt is None:
        receipt = archive.preflight(plan)
        save(receipt_path, receipt)
    return {"lane": lane, "work_unit_id": binding["work_unit_id"],
            "preflight_id": receipt["preflight_id"], "plan_sha256": receipt["plan_sha256"]}


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verified-model-sha", required=True, help="刚由原生内容哈希程序核实的快照")
    args = parser.parse_args()
    local_node = read(Path("D:/ai2050_native/_agent_home/node_service/node_credentials.json"))
    assert local_node["server"].rstrip("/") == CENTER
    staged = read(OUT / "staged-work-units.json")
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, "1.0.53")
    archive = Client(CENTER, token_file=TOKEN_FILE)
    results = []
    for lane, proposal in zip(("goodfire", "colour-memory"), staged["proposals"], strict=True):
        item = prepare(OUT.parent / lane, lane, local_node["node_id"], args.verified_model_sha,
                       center, archive, proposal)
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    write(OUT / "preflight-summary.json", {
        "recorded_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
        "node_id": local_node["node_id"], "preflights": results, "official_gpu_runs_started": 0,
    })


if __name__ == "__main__":
    main()
