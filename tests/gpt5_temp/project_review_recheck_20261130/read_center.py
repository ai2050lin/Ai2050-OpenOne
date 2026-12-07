"""Read-only audit of the trusted center. Save counts and receipt identities only."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.parse import quote

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from deploy.storage_policy import checked_dir
from scripts.prepare_fleet_release_review import Center

out = checked_dir(root / "tests/gpt5/result/project_review_recheck_20261130")
center = Center("https://server.ai2050.com", Path("D:/AI2050/ai2050-center-auth/admin_token"))
data = {"checked_utc": datetime.now(timezone.utc).isoformat(), "source": center.origin, "requests": []}
def get(path, public=False):
    try:
        doc = center.request(path, method="GET", public=public)
    except (ValueError, OSError) as exc:
        data["requests"].append([path, public, str(exc)])
        return {}
    data["requests"].append([path, public, 200])
    return doc

def keep(doc, *keys):
    return {k: doc[k] for k in keys if k in doc}

def save():
    (out/"production.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

data["health"] = keep(get("/api/health", True), "version", "service", "data_dir_in_release")
data["overview_version"] = keep(get("/api/platform/overview", True), "version", "platform_version")
project = get("/api/research/project-status", True)
data["project"] = keep(project, "checked_at", "center_version", "sources")
data["catalog"] = [{**keep(t, "type", "counts", "state")} for t in get("/api/research/data-catalog?limit=0", True).get("types", [])]
for name, path, public in (("public_fleet","/api/fleet/state",True),
                          ("private_fleet","/api/fleet/live/review",False)):
    doc = get(path, public)
    data[name] = keep(doc, "counts", "external_participation")
    data[name]["registry"] = keep(doc.get("registry") or {}, "available", "version", "counts")
data["linked_execution"] = get("/api/research/project-status/execution")
tasks = get("/api/fleet/tasks?limit=500").get("tasks", [])
data["private_tasks"] = {"returned": len(tasks), "kinds": Counter(t.get("kind") for t in tasks),
                         "receipts": sum(bool(t.get("submission_receipt")) for t in tasks),
                         "recomputations": sum(len(t.get("recomputations") or []) for t in tasks),
                         "conclusions": Counter((t.get("conclusion") or {}).get("status", "none") for t in tasks),
                         "cases": [{**keep(t, "task_id", "kind", "status"),
                                    "work": keep(t.get("work_unit") or {}, "work_unit_id","status","audit"),
                                    "primary": bool(t.get("submission_receipt")),
                                    "recomputations": len(t.get("recomputations") or []),
                                    "scope": (t.get("contract") or {}).get("claim_scope")}
                                   for t in tasks if t["task_id"] in ("FT-D2EC6874","FT-0AC47F8F")]}
ledger = get("/api/rules/overview", True)
rules = ledger.get("rules", [])
data["ledger"] = {**keep(ledger, "counts", "model_scope", "updated_at"),
                  "evidence_fields": Counter(k for r in rules for e in r.get("evidence",[]) if isinstance(e, dict) for k in e),
                  "run_linked_rules": sum(any(isinstance(e,dict) and (e.get("run_id") or e.get("receipt_sha256") or "/api/test-archive/runs/" in str(e)) for e in r.get("evidence",[])) for r in rules)}
storage = get("/api/admin/data/overview").get("storage", {})
data["center_storage"] = keep(storage,"computed_at","disk","total_bytes")
save()
print("Center scopes read", flush=True)
run = "routine-run-ss287sjf-1796043424863629100"
receipt = get("/api/test-archive/runs/"+run+"/receipt?verify=true")
local = json.loads((root / "tests/gpt5/result/routine/run-ss287sjf/server-receipt.json").read_text(encoding="utf-8-sig"))
data["measurement"] = {**keep(receipt,"run_id","archive_state","evidence_status","readback_verified",
                               "receipt_sha256","missing_core_roles","verified_at","manifest_sha256"),
                       "matches_local": bool(receipt and receipt.get("receipt_sha256")==local["receipt_sha256"]),
                       "retention":Counter(a["retention"] for a in receipt.get("artifacts",[]))}
save()
backlog = []
data["local_backlog"] = backlog
for group in ("glm5","gpt5"):
    for f in (root/"tests"/group/"result").rglob("review.json"):
        d = json.loads(f.read_text(encoding="utf-8-sig"))
        if d.get("archive_state") not in ("pending_upload","missing_artifacts","pending"):
            continue
        rid = d.get("server_run_id")
        row = {"file":str(f.relative_to(root)), "archive_state":d["archive_state"], "server_run_id":rid,
               "status":d.get("status")}
        if rid:
            meta = get("/api/test-archive/runs/" + quote(rid,safe=""))
            row["center"] = keep(meta, "state","archive_state")
            row["center_receipt"] = (meta.get("receipt") or {}).get("receipt_sha256")
        backlog.append(row)
for model in ("Qwen3-4B", "GLM4"):
    doc = get("/api/test-archive/runs?limit=4&model="+model)
    data.setdefault("other_models", {})[model] = {"count":doc.get("total"),
        "newest":[{**keep(r,"id","state","created","decision"),"model":(r.get("plan") or {}).get("model_id")} for r in doc.get("items",[])]}
save()
print("Saved",out/"production.json",flush=True)
