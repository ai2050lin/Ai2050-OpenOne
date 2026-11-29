"""Stage the two human-approved C022 discoveries without dispatching a GPU job."""

import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from verify_c022_center_online import CENTER, OUT, TOKEN_FILE, Center, check_center, write


def read(path):
    return json.loads(path.read_bytes())


def template_sha(body):
    names = ("tm_id", "version", "corpus", "research_adapter")
    identity = {name: body[name] for name in names}
    identity["runner_sha256"] = hashlib.sha256(body["runner"].encode()).hexdigest()
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def stage_template(center, folder, approval):
    body = read(folder / "template-registration.json")
    assert body["corpus"]["split_id"] == "discovery"
    assert body["research_adapter"]["contract_sha256"] == approval["canonical_sha256"]
    assert body["research_adapter"]["contract_id"] == approval["contract_id"]
    assert template_sha(body) == approval["template_design_sha256"]
    current = next((row for row in center.request("/api/templates")["templates"]
                    if row["tm_id"] == body["tm_id"]), None)
    if current is None:
        response = center.request("/api/templates", body)
        assert response["design_sha"] == approval["template_design_sha256"]
    readback = center.request("/api/templates/" + body["tm_id"])
    assert readback["status"] == "open" and readback["design_sha"] == approval["template_design_sha256"]
    assert readback["research_adapter"] == body["research_adapter"]
    return {"tm_id": body["tm_id"], "design_sha": readback["design_sha"],
            "contract_sha256": approval["canonical_sha256"]}


def bind(center, task, body):
    path = "/api/fleet/tasks/" + task["task_id"]
    submitted = center.request(path + "/work-unit", body, method="PUT")
    final = center.request(path)
    assert submitted["work_unit_supplement"] == final["work_unit_supplement"]
    assert final["contract_id"] == task["contract_id"] and final["contract"] == task["contract"]
    assert final["spec"] == task["spec"] and final["status"] == "proposed"
    assert final["work_unit"] is None  # Overlay persisted, queue entry not created.
    binding = final["work_unit_supplement"]
    assert binding["proposal_id"] == task["task_id"] and binding["review_card_id"] == body["review_card_id"]
    assert binding["spec"] == {
        "work_unit": dict(body["work_unit"], work_unit_id="WU-" + task["task_id"]),
        "work_unit_assets_reviewed_open": True,
    }
    center.request(path, public=True, expected=404)
    return {"task_id": task["task_id"], "original_contract_id": task["contract_id"],
            "review_card_id": binding["review_card_id"], "frozen_work_unit_id": binding["spec"]["work_unit"]["work_unit_id"],
            "status": "proposed", "queue_entry_created": False}


def main():
    evidence = read(OUT / "permissions-readback.json")
    browser = read(OUT / "browser.json")
    assert evidence["center"] == CENTER and evidence["version"] == "1.0.53"
    assert evidence["external_participation"] is False
    review_cards = {"FT-D2EC6874", "FT-1CF98742"}
    assert {row["card_id"] for row in evidence["archive_checks"]} == review_cards
    assert browser["origin"] == CENTER and browser["page_errors"] == 0
    assert {row["task_id"] for row in browser["results"]} == review_cards
    assert all(row["raw_points"] == 8 and row["rotates"] for row in browser["results"])
    approval = read(OUT.parent / "approval-decision.private.json")
    center = Center(CENTER, TOKEN_FILE)
    check_center(center, "1.0.53")
    queue = center.request("/api/research/work-units?limit=500")
    prior_work_count = queue["counts"]["work_units"]
    assert not any(row["contract_id"] in evidence["ready_contracts"] for row in queue["work_units"])
    ready = {row["contract_id"]: row["contract_sha256"] for row in queue["runnable_contracts"]}
    assert all(ready.get(cid) == sha for cid, sha in evidence["ready_contracts"].items())
    goodfire, colour = (OUT.parent / name for name in ("goodfire", "colour-memory"))
    old = center.request("/api/fleet/tasks/FT-5D3ECEFE")
    assert old["status"] == "proposed" and old["contract_id"] == "FC-f2a764181b07cdbdedae"
    colour_ready = stage_template(center, colour, approval["contracts"][1])
    old_supplement = read(colour / "old-proposal-supplement.json")
    color_task = bind(center, old, old_supplement)
    goodfire_ready = stage_template(center, goodfire, approval["contracts"][0])
    proposal = read(goodfire / "new-gpu-proposal.json")
    work_unit = proposal["spec"].pop("work_unit")
    proposal["spec"]["c022_contract_id"] = work_unit["contract_id"]
    candidates = center.request("/api/fleet/tasks?limit=500")["tasks"]
    existing = [row for row in candidates if row["kind"] == "gpu_request"
                and (row["title"] == proposal["title"] or row["spec"].get("c022_contract_id") == work_unit["contract_id"])]
    assert len(existing) <= 1
    if existing:
        task = existing[0]
        assert all(task[key] == proposal[key] for key in ("title", "kind", "contract", "spec"))
    else:
        task = center.request("/api/fleet/tasks", proposal, expected=201)
    goodfire_task = bind(center, task, {
        "review_card_id": "FT-D2EC6874", "expected_contract_id": task["contract_id"],
        "work_unit_assets_reviewed_open": True, "work_unit": work_unit,
    })
    final_queue = center.request("/api/research/work-units?limit=500")
    assert final_queue["counts"]["work_units"] == prior_work_count
    result = {"recorded_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
              "templates": [goodfire_ready, colour_ready], "proposals": [goodfire_task, color_task],
              "confirmed_no_dispatch": True,
              "online_gpu_nodes": len(center.request("/api/fleet/nodes", public=True)["nodes"])}
    write(OUT / "staged-work-units.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
