"""Read-only inventory of the trusted centre. Save metadata only, never download corpus or tensors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from scripts.prepare_fleet_release_review import Center

ORIGIN = "https://server.ai2050.com"
HASH = re.compile(r"(?<![a-zA-Z0-9])[a-f0-9]{64}(?![a-zA-Z0-9])")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{8,}")


def details(client, dest):
    dest = checked_dir(dest, 16 * 1024**2, operation="核对中心科研对象来源")
    catalog = json.loads((dest / "public.json").read_bytes())["catalog"]["types"]
    ids = [x["id"] for t in catalog if t["type"] == "goodfire_records" for x in t["items"]]
    uploads = json.loads((dest / "distributed.json").read_bytes())
    with ThreadPoolExecutor(max_workers=3) as pool:
        gf = list(pool.map(lambda rid: client.request("/api/test-archive/history/" + rid), ids))
        def result_meta(x):
            d = client.request("/api/admin/data/uploads/result/" + x["sha"])
            return {"sha": x["sha"], "model": x["model"], "subject": x["subject"],
                    "present": d["object_present"], "design_sha": d["design_sha"], "files": d["files"],
                    "task": d["task"], "audit_status": (d["audit"] or {}).get("status")}
        items = list(pool.map(result_meta, (x for x in uploads if x["source"] == "result")))
    save(dest / "distributed-files.json", items)
    save(dest / "goodfire-records.json", [{k:r.get(k) for k in ("id","title","runs","evidence","protocol","phase_sha256")} for r in gf])
    pub = client.request("/api/research-library/artifacts?limit=1000", public=True)
    if pub["total"] != len(pub["artifacts"]):
        raise ValueError("Additional public archive pages required")
    save(dest / "library-artifacts.json", [{k:a.get(k) for k in ("sha","model","kind","bytes","source")} for a in pub["artifacts"]])
    print("Goodfire records, distributed packages, published objects", len(gf), len(items), pub["total"], flush=True)


def run(client, dest):
    dest = checked_dir(dest, 128 * 1024**2, operation="数据中心只读保留审计")
    overview = client.request("/api/admin/data/overview?refresh=true")
    save(dest / "overview.json", {k: overview[k] for k in ("schema", "generated_at", "storage", "counts")})
    print("Volume", overview["storage"]["disk"], flush=True)
    public = {}
    for key, path in [("catalog", "/api/research/data-catalog?limit=100"), ("library", "/api/research-library/overview"),
                      ("goodfire35", "/api/goodfire-atlas/status"),
                      ("goodfire14", "/api/research/workspace/models/1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce/mlp-atlas")]:
        try:
            result = client.request(path, public=True)
            public[key] = result
        except ValueError as exc:
            public[key] = {"error": str(exc)}
    save(dest / "public.json", public)
    distributed = []
    for path, size, store in [("/api/admin/data/uploads", 400, distributed), ("/api/test-archive/runs", 50, [])]:
        offset = 0
        first = None
        totals = set()
        raw_refs = {}
        while True:
            page = client.request(path + "?" + urlencode({"limit": size, "offset": offset}))
            rows = page["items"]
            totals.add(page["total"])
            if first is None:
                first = [x["id"] for x in rows]
            if not rows and offset < page["total"]:
                raise ValueError("Unexpected empty page")
            for x in rows:
                if store is distributed:
                    store.append({k:x.get(k) for k in ("source","id","sha","subject","model","kind","bytes","status","files","at")})
                    continue
                p = x["plan"]
                receipt = x.get("receipt") or {}
                final = x.get("final") or {}
                plan_text = json.dumps(p, ensure_ascii=False)
                info = {k:x.get(k) for k in ("id","created","state","archive_state","decision","source_run_id","acquisition_key")}
                meta = (x["id"], p["title"], p.get("analysis", {}).get("method_version", ""), *p["family_ids"])
                info.update(title=p["title"], model=p["acquisition"]["model_id"], snapshot=p["acquisition"]["model_snapshot"],
                            mentions_goodfire=bool(re.search("goodfire", plan_text + " " + x["id"], re.I)),
                            named_goodfire=bool(re.search("goodfire", " ".join(meta), re.I)),
                            receipt_sha=receipt.get("receipt_sha256"), manifest_sha=receipt.get("manifest_sha256"),
                            file_refs=[{k:a.get(k) for k in ("sha256","size","role","name","retention","availability")}
                                       for a in final.get("artifacts", [])],
                            plan_hash_refs=sorted(set(HASH.findall(plan_text))))
                raw_refs[x["id"]] = set(RUN_ID.findall(plan_text))
                store.append(info)
            offset += len(rows)
            print(path, offset, "/", page["total"], flush=True)
            if offset >= page["total"]:
                break
        again = client.request(path + "?" + urlencode({"limit": size, "offset": 0}))
        unique = {(x.get("source"),x["id"]) for x in store}
        if len(totals) != 1 or len(unique) != offset or again["total"] != offset or first != [x["id"] for x in again["items"]]:
            raise ValueError("Listing changed during pagination; rerun inventory")
        if store is distributed:
            save(dest / "distributed.json", store)
        else:
            known = {x["id"] for x in store}
            for x in store:
                x["plan_run_refs"] = sorted(raw_refs[x["id"]] & (known - {x["id"]}))
            save(dest / "archive.json", store)
    save(dest / "capture.json", {"utc": datetime.now(timezone.utc).isoformat(), "center": ORIGIN,
                                 "scope":"Current registered metadata and aggregate directory sizes; no remote writes or tensor downloads."})


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--token-file", required=True, type=Path)
    args.add_argument("--output", required=True, type=Path)
    args.add_argument("--details", action="store_true")
    opt = args.parse_args()
    (details if opt.details else run)(Center(ORIGIN, opt.token_file), opt.output)
