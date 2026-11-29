"""Verify the first real pending result against the private archive and public packs."""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from urllib.parse import quote
from zoneinfo import ZoneInfo

from verify_c022_center_online import CENTER, OUT, TOKEN_FILE, Center, check_center, scan_public_pack, write
from deploy.test_archive_client import Client
from shared.dist_protocol.test_archive import digest


def main():
    center = Center(CENTER, TOKEN_FILE)
    archive = Client(CENTER, token_file=TOKEN_FILE)
    check_center(center, "1.0.53")
    result = json.loads((OUT / "executed/goodfire/result.json").read_bytes())
    sha, run_id, unit_id = (result[key] for key in ("result_sha", "run_id", "work_unit_id"))
    path = "/api/results/" + sha
    center.request(path, public=True, expected=404)
    raw = center.request(path)
    assert raw["sha"] == sha and raw["kind"] == "real"
    assert raw["summary"]["_research_work_unit"]["work_unit_id"] == unit_id
    fact = center.request("/api/fleet/results/" + sha + "/fact")
    assert fact["result_present"] and fact["audit_status"] == "pending" and fact["kind"] == "real"
    assert "FT-0AC47F8F" in fact["fleet_tasks"]
    run = archive.request("/runs/" + run_id)
    receipt = archive.request("/runs/" + run_id + "/receipt?verify=true")
    assert run["state"] == "completed" and receipt["archive_state"] == "server_verified"
    assert receipt["readback_verified"] and run["receipt"]["receipt_sha256"] == receipt["receipt_sha256"]
    assert receipt["plan_sha256"] == digest(run["plan"])
    saved = {a["name"]: a for a in receipt["artifacts"]}
    for name, data in raw["files"].items():
        payload = base64.b64decode(data, validate=True)
        assert hashlib.sha256(payload).hexdigest() == saved[name]["sha256"]
        assert len(payload) == saved[name]["size"]
    center.request("/api/test-archive/runs/" + run_id + "/receipt?verify=true", public=True, expected=401)
    center.request("/api/test-archive/objects/" + saved["reference-fields.npz"]["sha256"], public=True, expected=401)
    protected = {sha, unit_id, run_id, receipt["receipt_sha256"],
                 *(saved[name]["sha256"] for name in raw["files"])}
    markers = {value.encode() for value in protected}
    tm = quote(raw["tm_id"], safe="")
    for path in (
        "/api/results?tm_id=" + tm, "/api/agg/" + tm, "/api/agg/" + tm + "/v1",
        "/api/audit/queue?status=all", "/api/research/work-units?limit=500",
    ):
        data = json.dumps(center.request(path, public=True), ensure_ascii=False).encode()
        assert not any(marker in data for marker in markers), path
    print("管理员已核对待审结果与私有归档回执。正在扫描匿名数据包。", flush=True)
    pack_paths = [("/api/platform/datapack", True), ("/api/platform/datapack/extra/research-library", True),
                  ("/api/platform/datapack/extra/" + quote("tm:" + raw["tm_id"], safe=""), False)]
    with ThreadPoolExecutor(max_workers=3) as workers:
        packs = list(workers.map(lambda item: scan_public_pack(center, item[0], markers,
                                                               must_exist=item[1]), pack_paths))
    data = {"checked_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
            "passed": True, "work_unit_id": unit_id, "result_sha": sha, "run_id": run_id,
            "admin_receipt_sha256": receipt["receipt_sha256"], "readback_work_unit_files": len(raw["files"]),
            "anonymous_result_status": 404, "admin_audit_status": "pending",
            "external_participation": False, "packs": packs}
    write(OUT / "online-result-privacy.json", data)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
