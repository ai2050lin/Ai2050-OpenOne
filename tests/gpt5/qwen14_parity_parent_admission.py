"""Read the private archive identity of each pilot parent and check the recovery volume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request

from qwen14_goodfire_parity_inventory import INDEX, OUT, ROOT, SNAPSHOT
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from scripts.prepare_fleet_release_review import Center
from shared.dist_protocol.test_archive import file_sha


def missing_objects(client, digests):
    def missing(sha):
        request = Request(client.base + "/api/test-archive/objects/" + sha,
                          headers={**client.auth, "Range": "bytes=0-0"})
        try:
            with client.http.open(request, timeout=45) as response:
                if response.status not in (200, 206):
                    raise ValueError("Unrecognized object readback status")
            return False
        except HTTPError as exc:
            if exc.code != 404:
                raise
            return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [sha for sha, flag in zip(digests, pool.map(missing, digests), strict=True) if flag]


def historical_sources(client, index):
    parents = {}
    fields = {}
    for block in index["blocks"]:
        number, parent = block["block"], block["source_run"]
        if number < 18:
            continue
        if parent not in parents:
            path = (ROOT / block["artifacts"]["profile"]["path"]).with_name("manifest.json")
            manifest = json.loads(path.read_bytes())
            if manifest["model_snapshot"] != SNAPSHOT or manifest["run_id"] != parent:
                raise ValueError("Historical manifest identity differs")
            fields[parent] = {f["path"]: f for f in manifest["files"]}
            history = client.request("/history?" + urlencode({"q": parent, "limit": 100}))
            records = history.get("items", history.get("records", []))
            parents[parent] = {
                "local_manifest": path.relative_to(ROOT).as_posix(), "manifest_sha256": file_sha(path),
                "history_exact_query_total": history["total"],
                "history_matches": [{"id": r.get("id", r.get("record_id")), "title": r.get("title")}
                                    for r in records],
                "fields": [],
            }
        entry = fields[parent][f"B{number}-A.npy"]
        parents[parent]["fields"].append({"block": number, "sha256": entry["sha256"], "bytes": entry["bytes"]})
    required = [r for parent in parents.values() for r in parent["fields"]]
    if sorted(r["block"] for r in required) != list(range(18, 40)):
        raise ValueError("Historical source layer gap")
    absent = set(missing_objects(client, [r["sha256"] for r in required]))
    for row in required:
        row["final_object_present"] = row["sha256"] not in absent
    report = {"schema": "qwen14_parity_historical_fields.v1", "snapshot": SNAPSHOT,
              "checked_utc": datetime.now(timezone.utc).isoformat(), "parents": parents}
    save(OUT / "historical-fields.private.json", report)
    print(f"{sum(r['final_object_present'] for r in required)}/{len(required)} layer A objects available",
          {k: p["history_exact_query_total"] for k, p in parents.items()})


def main(token_file, historical=False):
    checked_dir(OUT, 4*1024**2, operation="14B 源运行准入盘点")
    client = Client(token_file=token_file)
    index = json.loads((OUT / "source-inventory.json").read_bytes())
    if index["snapshot"] != SNAPSHOT or file_sha(OUT/"pilot-addresses.json") != index["pilot_address_sha256"]:
        raise ValueError("Pilot source identity changed")
    if historical:
        return historical_sources(client, index)
    admin = Center(client.base, token_file)
    disk = admin.request("/api/admin/data/overview")["storage"]
    parents = {}
    for item in index["blocks"]:
        parent = item["source_run"]
        if parent in parents:
            continue
        path = "/runs/" + parent
        try:
            source = client.request(path)
        except RuntimeError as exc:
            if "HTTP 404 at /runs/" not in str(exc):
                raise
            source = None
        aliases = client.request("/runs?" + urlencode({"q": parent, "model": "Qwen3-14B", "limit": 200}))
        row = {"direct_registration": source is not None, "matching_metadata_count": aliases["total"],
               "matching_ids": [x["id"] for x in aliases["items"]], "blocks": [
                   b["block"] for b in index["blocks"] if b["source_run"] == parent]}
        if source:
            if source["id"] != parent or source["plan"]["acquisition"]["model_snapshot"] != SNAPSHOT:
                raise ValueError("Unexpected registered parent")
            row.update(state=source["state"], archive_state=source["archive_state"],
                       acquisition_key=source["acquisition_key"], plan_sha256=source["plan_sha"])
        parents[parent] = row
    early = next(iter(parents))
    directory = (ROOT/index["blocks"][0]["artifacts"]["profile"]["path"]).parent
    manifest = directory / "archive-files.json"
    retained = [directory/e["path"] for e in json.loads(manifest.read_bytes())["files"]
                if e["retention"] != "scratch"]
    recovery = {"run_id": early, "files": len(retained), "bytes_before_server_dedup": sum(p.stat().st_size for p in retained),
                "manifest": manifest.relative_to(ROOT).as_posix(), "manifest_sha256": file_sha(manifest),
                "center_volume_free_bytes": disk["disk"]["free"], "volume_measured_unix": disk["computed_at"]}
    frozen = {e["path"]: e for e in json.loads(INDEX.read_bytes())["archive_files"]}
    unique = {}
    for f in retained:
        meta = frozen[f.relative_to(ROOT).as_posix()]
        if f.stat().st_size != meta["bytes"]:
            raise ValueError("Recovery file size differs")
        unique[meta["sha256"]] = meta["bytes"]

    absent = missing_objects(client, list(unique))
    recovery.update(distinct_objects=len(unique), missing_final_objects=len(absent),
                    missing_final_object_bytes=sum(unique[h] for h in absent))
    report = {"schema": "qwen14_parity_parent_admission.v1", "checked_utc": datetime.now(timezone.utc).isoformat(),
              "snapshot": SNAPSHOT, "parents": parents, "early_recovery": recovery}
    save(OUT/"parent-admission.private.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--historical", action="store_true", help="Check B18–B39 manifests and archive object identities")
    args = parser.parse_args()
    main(args.token_file, args.historical)
