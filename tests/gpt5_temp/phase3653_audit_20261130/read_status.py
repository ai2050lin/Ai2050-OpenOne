"""Query production metadata and compare the proposed ledger with existing run receipts."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
from urllib.parse import quote

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from deploy.storage_policy import checked_dir
from scripts.prepare_fleet_release_review import Center

out = checked_dir(root / "tests/gpt5/result/phase3653_audit_20261130")
server = Center("https://server.ai2050.com", Path("D:/AI2050/ai2050-center-auth/admin_token"))
def read(path, public=False):
    return server.request(path, method="GET", public=public)
def local(path):
    return json.loads((root/path).read_text(encoding="utf-8-sig"))

doc = {"at":datetime.now().astimezone().isoformat(), "version":read("/api/health", True)["version"]}
doc["ledger"] = read("/api/rules/overview",True)["counts"]
doc["disk"] = read("/api/admin/data/overview")["storage"]["disk"]
review = read("/api/fleet/live/review")
doc["fleet"] = {"counts":review["counts"], "external":review["external_participation"],
                "registry":review["registry"].get("available")}
tasks=read("/api/fleet/tasks?limit=500")["tasks"]
doc["replications"] = sum(len(t.get("recomputations") or []) for t in tasks)
doc["tasks_read"] = len(tasks)
doc["references"] = []
cache = {}
for rule in local("data/rules/ledger.json")["rules"][-5:]:
    for e in rule["evidence"]:
        run = e.get("run")
        if not run:
            continue
        if run not in cache:
            # The panel is verified against its stored objects. Other checks compare ledger to signed receipt identity.
            verify = "true" if "ss287sjf" in run else "false"
            try:
                receipt = read("/api/test-archive/runs/"+quote(run,safe="")+"/receipt?verify="+verify)
            except ValueError as exc:
                receipt = {"error":str(exc)}
            cache[run] = {k:receipt.get(k) for k in ("error","receipt_sha256","archive_state","evidence_status","readback_verified")}
        meta = cache[run]
        doc["references"].append({"rule":rule["id"],"run":run,"claimed":e.get("receipt_sha256"),
            "match":bool(meta["receipt_sha256"] and e.get("receipt_sha256")==meta["receipt_sha256"]), **meta})
doc["backlog"] = []
for row in local("tests/glm5/result/archive_backlog_plan_20261130.json"):
    run=row.get("run_id")
    remote = read("/api/test-archive/runs/"+quote(run,safe="")) if run else {}
    doc["backlog"].append({"record":row["record"],"run":run,"local_class":row["class"],
        "expected":row.get("expected"),"local_outcome":row.get("outcome"),"state":remote.get("state"),
        "archive_state":remote.get("archive_state"),"receipt":(remote.get("receipt") or {}).get("receipt_sha256")})
(out/"center.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf-8")
print("Online",doc["at"],doc["version"],doc["ledger"]["total"],doc["disk"]["free"],doc["replications"])
for x in doc["references"]:
    print(x["rule"],x["run"],x["match"],x["receipt_sha256"],x["error"])
print("Backlog",Counter((r["local_class"],r["state"],r["archive_state"]) for r in doc["backlog"]))
