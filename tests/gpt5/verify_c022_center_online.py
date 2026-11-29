"""Verify the live 1.0.53 privacy boundary and two archived replay receipts."""

import gzip
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from scripts.prepare_fleet_release_review import Center, check_center

OUT = ROOT / "tests/gpt5/result/fleet_work_unit_approval_v1/c022-authorized/online-1.0.53"
HISTORICAL = ROOT / "tests/gpt5/result/fleet_release_1_0_51_recheck"
TOKEN_FILE = Path("D:/AI2050/ai2050-center-auth/admin_token")
CENTER = "https://server.ai2050.com"


def inspect_archive(center, card):
    path = "/api/fleet/tasks/" + card["task_id"]
    archive = "/api/test-archive/runs/" + quote(card["run_id"], safe="")
    center.request(path, public=True, expected=404)
    center.request(card["replay_url"], public=True, expected=401)
    center.request(archive + "/receipt?verify=true", public=True, expected=401)
    detail = center.request(path)
    link = next(row for row in detail["evidence"] if row["run_id"] == card["run_id"]
                and row["case_id"] == card["case_id"] and row["receipt_sha"] == card["bound_receipt_sha256"])
    receipt = center.request(archive + "/receipt?verify=true")
    assert receipt["archive_state"] == "server_verified" and receipt["readback_verified"] is True
    assert receipt["receipt_sha256"] == card["bound_receipt_sha256"]
    artifact = next(row for row in receipt["artifacts"] if row["name"] == link["replay_name"]
                    and row["availability"] == "uploaded" and row["role"] == "derived")
    replay_sha = artifact["sha256"]
    object_path = "/api/test-archive/objects/" + replay_sha
    center.request(object_path, public=True, expected=401)
    body = center.request(object_path, raw=True)
    assert hashlib.sha256(body).hexdigest() == replay_sha and len(body) == artifact["size"]
    return {"card_id": card["task_id"], "run_id": card["run_id"],
            "source_receipt_sha256": receipt["receipt_sha256"], "archive_server_verified": True,
            "replay_object_sha256": replay_sha, "replay_object_sha256_verified": True,
            "negative_access_statuses": [404, 401, 401, 401]}


def scan_public_pack(center, path, markers, *, must_exist):
    """Read a public gzip pack to EOF without saving or logging public rows."""
    tails = max(map(len, markers)) - 1
    size = 0
    try:
        with center.http.open(Request(CENTER + path), timeout=100) as response:
            assert response.status == 200
            with gzip.GzipFile(fileobj=response) as source:
                previous = b""
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    window = previous + chunk
                    if any(value in window for value in markers):
                        raise ValueError(f"公开包含受保护的身份或产物标记：{path}")
                    if size > 3 * 1024**3:
                        raise ValueError(f"公开包超过本轮缓存扫描预算：{path}")
                    previous = window[-tails:]
            return {"path": path, "status": 200, "scanned_uncompressed_bytes": size,
                    "protected_marker_matches": 0}
    except HTTPError as exc:
        if exc.code != 404 or must_exist:
            raise
        return {"path": path, "status": 404}


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    target = checked_dir(OUT, 32 * 1024**2, operation="1.0.53 正式中心权限验收")
    cards = json.loads((HISTORICAL / "private-cards.json").read_text(encoding="utf-8"))
    (target / "private-cards.json").write_bytes((HISTORICAL / "private-cards.json").read_bytes())
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, "1.0.53")
    approval = json.loads((OUT.parent / "approval-decision.private.json").read_bytes())
    types = ("TM-FLEET-GOODFIRE-B39-V1", "TM-FLEET-COLOUR-B20-LATE-V-V1")
    rows = center.request("/api/research/work-units?limit=500")
    public_work = center.request("/api/research/work-units?limit=500", public=True)
    assert not public_work["work_units"], "匿名 Work Unit 端点返回了执行记录"
    approved = {row["contract_id"]: row["canonical_sha256"] for row in approval["contracts"]}
    ready = {row["contract_id"]: row["contract_sha256"] for row in rows["runnable_contracts"]}
    assert all(ready.get(cid) == sha for cid, sha in approved.items())
    approved_hashes = {row["result_sha"] for row in rows["work_units"] if row["result_sha"]}
    archived = [inspect_archive(center, card) for card in cards]
    markers = {a[key] for a in archived for key in ("source_receipt_sha256", "replay_object_sha256", "card_id")}
    markers |= {row["work_unit_id"] for row in rows["work_units"]} | approved_hashes
    markers = {s.encode() for s in markers}
    public_results = []
    for tm in types:
        query = "/api/results?tm_id=" + tm
        assert not center.request(query, public=True)["results"]
        public_results.append({"path": query, "visible_results": 0})
    for sha in sorted(approved_hashes):
        endpoint = "/api/results/" + sha
        center.request(endpoint, public=True, expected=404)
        data = center.request(endpoint)
        assert data["sha"] == sha and data["files"]
        fact = center.request("/api/fleet/results/" + sha + "/fact")
        assert fact["result_present"]
        public_results.append({"path": endpoint, "anonymous_status": 404,
                               "admin_result_present": True, "audit_status": fact["audit_status"]})
    for check in archived:
        # The replay object belongs to the private Test Archive. This is a
        # negative control, distinct from an uploaded Work Unit result.
        endpoint = "/api/results/" + check["replay_object_sha256"]
        center.request(endpoint, public=True, expected=404)
    pack = [("/api/platform/datapack", True), ("/api/platform/datapack/extra/research-library", True)]
    pack += [("/api/platform/datapack/extra/" + quote("tm:" + tm, safe=""), False) for tm in types]
    with ThreadPoolExecutor(max_workers=4) as workers:
        packs = list(workers.map(lambda entry: scan_public_pack(center, entry[0], markers,
                                                                 must_exist=entry[1]), pack))
    evidence = {
        "center": CENTER, "version": "1.0.53", "external_participation": False,
        "checked_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
        "ready_contracts": approved, "formal_work_units": rows["counts"]["work_units"],
        "formal_work_unit_results_checked": len(approved_hashes), "public_results": public_results,
        "archive_checks": archived, "anonymous_packs": packs,
        "scope": "Production reads only. No substitute Work Unit artifacts were introduced.",
    }
    write(target / "permissions-readback.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
