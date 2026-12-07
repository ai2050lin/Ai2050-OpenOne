import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from urllib.parse import urlencode

root = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
from scripts.prepare_fleet_release_review import Center
from deploy.storage_policy import checked_dir

center = Center("https://server.ai2050.com", Path("D:/AI2050/ai2050-center-auth/admin_token"))
out = checked_dir(root/"tests/gpt5/result/project_review_recheck_20261130")
detail = {"checked_utc":datetime.now(timezone.utc).isoformat()}
detail["config_version"] = center.request("/api/platform/config",public=True).get("version")
claims = center.request("/api/fleet/claims?limit=500")["claims"]
detail["claims"] = [{k:r[k] for k in ("kind","status","task_id","adjudicated_by","adjudicated_at") if k in r} for r in claims]
detail["claim_notes_present"] = [bool(r.get("adjudication_note")) for r in claims]
rules = center.request("/api/rules/overview",public=True)["rules"]
detail["ledger_run_entries"] = [{k:e[k] for k in ("run","artifact_sha256") if k in e} for r in rules for e in r.get("evidence",[]) if isinstance(e,dict) and "run" in e]
detail["archive_examples"] = {}
for model in ("qwen3-4b","glm4","Qwen/Qwen3-4B","qwen3-14b"):
    query = center.request("/api/test-archive/runs?"+urlencode({"model":model,"limit":2}))
    detail["archive_examples"][model] = {"total":query["total"],"latest":[{
        **{k:r[k] for k in ("id","created","decision","state","archive_state") if k in r},
        "model":r["plan"]["acquisition"]["model_id"]} for r in query["items"]]}
(out/"production-detail.json").write_text(json.dumps(detail,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(detail,ensure_ascii=False)[:2100])
