"""Run one approved discovery Work Unit and archive the native output."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shutil
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from verify_c022_center_online import CENTER, OUT, ROOT, TOKEN_FILE, Center, check_center, write
from scripts.prepare_fleet_release_review import NoRedirect
from deploy import node_agent as node
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


def read(path):
    return json.loads(path.read_bytes())


def read_trust(creds):
    req = Request(CENTER + "/api/fleet/seats/C022-discovery-trust-check-no-seat",
                  data=b'{"status":"idle"}', method="PUT",
                  headers={"X-Node-Token": creds["node_token"], "Content-Type": "application/json"})
    try:
        with build_opener(NoRedirect()).open(req, timeout=20) as response:
            raise RuntimeError(f"unexpected trust response {response.status}")
    except HTTPError as exc:
        if exc.code != 404 or json.load(exc).get("detail") != "seat not found":
            raise RuntimeError(f"trusted-node check failed: HTTP {exc.code}") from None


def archive_files(lane, directory, workspace, out, plan, corpus, queue_id, result_sha, log):
    retained = directory / "retained"
    retained.mkdir(exist_ok=True)
    copies = []

    def keep(source, name, role, retention="core"):
        if source is not None and source.is_file():
            shutil.copyfile(source, retained / name)
            copies.append({"path": name, "role": role, "retention": retention})

    save(retained / "protocol.json", plan)
    copies.append({"path": "protocol.json", "role": "protocol", "retention": "core"})
    keep(OUT / lane / "environment.json", "environment.json", "reproducibility")
    keep(workspace / "bundle/runner.py", "runner.py", "script")
    keep(workspace / "research_work_unit.json", "work-unit.json", "reproducibility")
    for name, role in (
        ("summary.json", "results"), ("case_results.json", "case_results"),
        ("reference-fields.npz", "native_field"), ("run-progress.log", "log"),
        ("site-controls.jsonl", "evidence"), ("failed-site-sample.npz", "native_field"),
    ):
        keep(out / name, name, role, "important" if role in ("evidence", "native_field") else "core")
    keep(workspace / "private-calibration/all-failed-sites.npz", "all-failed-sites.npz",
         "native_field", "important")
    log.flush()
    keep(directory / "node.log", "node.log", "log")
    if lane == "colour-memory":
        keep(ROOT / corpus["open_questions_file"], "questions.jsonl", "questions")
    else:
        original = next(card for card in read(OUT / "private-cards.json") if card["task_id"] == "FT-D2EC6874")
        assert [original["case_id"]] == corpus["open_case_ids"]
        save(retained / "questions.json", {"case_id": original["case_id"], "input_ids": original["token_ids"],
                                           "source_run_id": original["run_id"]})
        copies.append({"path": "questions.json", "role": "questions", "retention": "core"})
    save(retained / "queue-link.json", {"queue_task_id": queue_id, "result_sha": result_sha})
    copies.append({"path": "queue-link.json", "role": "reproducibility", "retention": "core"})
    spec = retained / "files.json"
    save(spec, {"schema": "research_test_files.v1", "files": copies})
    return spec


def run(lane, directory, log):
    plan = read(OUT / lane / "plan.json")
    validate_plan(plan)
    preflight = read(OUT / lane / "preflight.json")
    assert digest(plan) == preflight["plan_sha256"]
    environment = read(OUT / lane / "environment.json")
    assert digest(environment) == plan["acquisition"]["environment_sha256"]
    centre = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    check_center(centre, "1.0.53")
    creds = read(Path("D:/ai2050_native/_agent_home/node_service/node_credentials.json"))
    assert creds["server"].rstrip("/") == CENTER and creds["node_id"] == "NODE-9391"
    read_trust(creds)
    staged = read(OUT / "staged-work-units.json")
    selected = staged["proposals"][0 if lane == "goodfire" else 1]
    path = "/api/fleet/tasks/" + selected["task_id"]
    if lane == "colour-memory":
        previous = read(OUT / "online-result-privacy.json")
        assert previous["passed"] and previous["work_unit_id"] == staged["proposals"][0]["frozen_work_unit_id"]
    task = centre.request(path)
    assert task["status"] == "proposed" and task["work_unit"] is None
    unit = task["work_unit_supplement"]["spec"]["work_unit"]
    selection = plan["analysis"]["selection"]
    assert unit["work_unit_id"] == selection["work_unit_id"] and unit["contract_sha256"] == selection["contract_sha256"]
    assert unit["resource_request"]["gpu_hours"] == (0.25 if lane == "goodfire" else 2.0)
    prepared = read(OUT.parent / lane / "template-registration.json")
    corpus = prepared["corpus"]
    checked_dir(directory, corpus["peak_disk_bytes"], operation="C022 正式 Work Unit")
    assert all(file_sha(ROOT / f) == sha for f, sha in corpus["source_sha256"].items())
    model = (ROOT / "models/hf/Qwen3-14B").resolve(strict=True)
    assert file_sha(model / "tokenizer.json") == unit["tokenizer_sha256"]
    decision = next(r for r in read(OUT / "acceptance-summary.json")["dedup_decisions"] if r["lane"] == lane)
    run_id = "c022-" + lane + "-" + selected["task_id"].lower()
    registered = archive.start(preflight, run_id, decision["suggested_registration_decision"],
                               decision["reason"], decision["source_run_id"])
    assert registered["state"] == "running" and registered["id"] == run_id
    save(directory / "registration.json", registered)
    permit = directory / "run-permit.json"
    save(permit, {"state": "running", "run_id": run_id, "contract_sha256": unit["contract_sha256"],
                  "work_unit_id": unit["work_unit_id"], "preflight_id": preflight["preflight_id"],
                  "plan_sha256": preflight["plan_sha256"]})
    queue_id = result_sha = ""
    workspace = directory / "unclaimed"
    out = workspace / "outputs"
    done = Event()
    heartbeat = None
    failure = None
    try:
        bound = centre.request(path + "/approve", {})
        queue = bound["work_unit"]
        assert queue["status"] == "queued" and queue["work_unit_id"] == unit["work_unit_id"]
        queue_id = queue["queue_task_id"]
        workspace = directory / queue_id
        out = workspace / "outputs"
        save(directory / "dispatch.json", queue)
        token = creds["node_token"]
        args = SimpleNamespace(server=CENTER, python=sys.executable, model_path=str(model),
                               model_id=unit["model_id"], model_rev=unit["model_snapshot_id"],
                               tokenizer_sha256=unit["tokenizer_sha256"], dtype=unit["precision"],
                               gpu="NVIDIA GeForce RTX 5080", seed=unit["seed"],
                               run_timeout=int(3600 * unit["resource_request"]["gpu_hours"]))
        _, lease = node.http_json(CENTER + "/api/tasks/claim", "POST", {
            "tm_id": unit["tm_id"], "model_id": args.model_id, "model_rev": args.model_rev,
            "tokenizer_sha256": args.tokenizer_sha256, "dtype": args.dtype, "seed": args.seed,
            "gpu": args.gpu, "job_kind": "family_test", "vram_free_mb": node._vram_free_mb(),
        }, token=token)
        assert lease["task_id"] == queue_id and lease["work_unit_id"] == unit["work_unit_id"]
        assert lease["design_sha"] == selection["template_design_sha"]
        assert lease["files"]["runner.py"] == prepared["runner"]
        now = time.monotonic()

        def beat():
            while not done.wait(100):
                memory = node._vram_free_mb()
                elapsed = time.monotonic() - now
                count = len(corpus["open_case_ids"])
                completed = count if (out / "case_results.json").is_file() else 0
                used = environment["vram_mib"] - memory if memory is not None else "无"
                print(f"{lane} · 已报告 {completed}/{count} · 已用 {elapsed:.0f}s · "
                      f"预算剩余 {max(0,args.run_timeout-elapsed):.0f}s · 显存已用 {used} MiB", flush=True)
                try:
                    node.http_json(CENTER + f"/api/tasks/{queue_id}/heartbeat", "PUT",
                                   {"vram_free_mb": memory}, token=token)
                except (OSError, RuntimeError) as exc:
                    print(f"heartbeat: {type(exc).__name__}", flush=True)

        heartbeat = Thread(target=beat, daemon=True)
        heartbeat.start()
        print(f"{lane} 已领取 {queue_id}，预算 {args.run_timeout}s", flush=True)
        with patch.dict(os.environ, {
            "AI2050_FLEET_REVIEW_ROOT": str(ROOT), "AI2050_FLEET_REVIEW_RUN_JSON": str(permit),
            "AI2050_GPU_LOCK_WAIT": "60", "AI2050_NATIVE_DIR": "off",
        }):
            out = node.execute_task(args, lease, directory)
        result = read(out / "summary.json")
        assert result["status"] == "real" and result["run_id"] == run_id and result["work_unit_id"] == unit["work_unit_id"]
        assert all((out / name).is_file() for name in unit["required_artifacts"])
        result_sha = node.upload_outputs(args, creds, lease, out)
        link = centre.request(path)["work_unit"]
        assert link["status"] == "done" and link["result_sha"] == result_sha and link["audit"] == "pending"
        save(directory / "queue-receipt.json", link)
    except Exception as exc:
        failure = exc
        print(f"受阻 {type(exc).__name__}: {exc}", flush=True)
        if queue_id and not result_sha and workspace.is_dir():
            try:
                node.http_json(CENTER + f"/api/tasks/{queue_id}/complete", "POST",
                               {"status": "failed", "note": str(exc)[:300]}, token=creds["node_token"])
            except (OSError, RuntimeError):
                pass
    finally:
        done.set()
        if heartbeat:
            heartbeat.join(timeout=15)
    files = archive_files(lane, directory, workspace, out, plan, corpus, queue_id, result_sha, log)
    received = archive.submit(run_id, files, "failed" if failure else "completed",
                              f"{lane} 真实发现题归档 · {queue_id} · {result_sha or '未产出'}")
    if failure:
        raise failure
    assert received["archive_state"] == "server_verified" and received["readback_verified"] is True
    write(directory / "result.json",
          {"run_id": run_id, "work_unit_id": unit["work_unit_id"], "queue_task_id": queue_id,
           "result_sha": result_sha, "archive_receipt_sha256": received["receipt_sha256"],
           "audit": "pending", "summary": result})
    return read(directory / "result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("goodfire", "colour-memory"))
    args = parser.parse_args()
    out = checked_dir(OUT / "executed", operation="正式发现题运行目录") / args.lane
    out.mkdir(exist_ok=False)
    with (out / "node.log").open("x", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        result = run(args.lane, out, log)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
