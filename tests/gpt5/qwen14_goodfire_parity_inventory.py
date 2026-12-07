"""Inventory existing atlas artifacts and work ranges. Does not run models or score labels."""
import argparse
from datetime import datetime, timezone
import hashlib
import heapq
from math import ceil
from pathlib import Path
import json
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import file_sha

RESULT = ROOT / "tests/gpt5/result"
INDEX = RESULT / "qwen14_goodfire_early_v2/atlas-index.json"
REFERENCE = RESULT / "goodfire_public_neuron_atlas/verification.json"
OUT = RESULT / "qwen14_goodfire_parity"
SNAPSHOT = "1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce"
WIDTH = 17408
SHARD = 512


def source_inventory():
    index = json.loads(INDEX.read_bytes())
    reference = json.loads(REFERENCE.read_bytes())
    blocks = sorted(index["blocks"], key=lambda row: row["block"])
    if (index["model_snapshot"] != SNAPSHOT or [r["block"] for r in blocks] != list(range(40))
            or any(r["units"] != WIDTH for r in blocks) or index["native_units"] != len(blocks)*WIDTH):
        raise ValueError("Unexpected native address space")
    if (reference["release"] != "2026-11-09-082204" or reference["sqlite_quick_check"] != "ok"
            or reference["pole_slots"] != 2*reference["neurons"]
            or reference["coverage"]["mapped_text"] != reference["map_points"]):
        raise ValueError("Unexpected Goodfire reference")
    pole_slots = 2 * index["native_units"]
    def equivalent(n):
        return (n*pole_slots + reference["pole_slots"]-1) // reference["pole_slots"]
    parents = []
    for row in blocks:
        # Verify the artifacts used for discovery; full raw-field checks remain with the source audits.
        sources = {k: row["files"][k] for k in ("profile", "candidate_contexts", "readout")}
        for meta in sources.values():
            relative = Path(meta["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unexpected source path: {relative}")
            # Historical runs may be project junctions onto the research volume.
            p = (ROOT / relative).resolve(strict=True)
            if p.stat().st_size != meta["bytes"] or file_sha(p) != meta["sha256"]:
                raise ValueError(f"Source identity mismatch at B{row['block']}: {p.name}")
        parents.append({"block": row["block"], "source_run": row["run_id"], "artifacts": sources})
    return {
        "schema": "qwen14_goodfire_parity_inventory.v1", "checked_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot": SNAPSHOT, "model": "Qwen3-14B", "index_sha256": file_sha(INDEX),
        "reference": {"release": reference["release"], "audit_sha256": file_sha(REFERENCE),
                      "slots": reference["pole_slots"], "labelled_and_mapped": reference["map_points"],
                      "deep_cards": reference["public_detail_poles"]},
        "native_units": index["native_units"], "pole_slots": pole_slots, "verified_source_artifacts": len(parents)*3,
        "parity_minima": {"labelled_and_searchable_poles": equivalent(reference["map_points"]),
                          "deep_card_distinct_poles": equivalent(reference["public_detail_poles"])},
        "baseline": {"accepted_pole_labels": None, "comparable_deep_cards": None,
                     "reason": "No consolidated pole-level acceptance ledger was supplied. Keywords are discovery material."},
        "sharding": {"units_per_shard": SHARD, "shards_per_block": ceil(WIDTH/SHARD),
                     "total_shards": len(blocks)*ceil(WIDTH/SHARD), "unit_range": "[512*k, min(512*(k+1),17408))",
                     "counting_key": ["snapshot", "block", "unit", "pole"]},
        "blocks": parents,
    }


def center_lookup(token_file):
    client = Client(token_file=token_file)
    queries = []
    for term in ("Goodfire", "极标签", "深度研究卡"):
        filters = {"model": "Qwen3-14B", "q": term}
        result = client.request("/runs?" + urlencode(filters))
        rows = [{k: row.get(k) for k in ("id", "state", "archive_state")}
                for row in result["items"]]
        queries.append({"filters": filters, "total": result["total"], "returned": rows})
    return {"checked_utc": datetime.now(timezone.utc).isoformat(), "center": client.base,
            "scope": "registered records, term search only; each new analysis requires its own plan preflight",
            "queries": queries}


def pilot_addresses(inventory):
    rows = []
    for block in inventory["blocks"]:
        prefix = f"{SNAPSHOT}|v1|{block['block']}|"
        units = heapq.nsmallest(10, range(WIDTH), key=lambda u: hashlib.sha256(f"{prefix}{u}".encode()).digest())
        for unit in units:
            for pole in ("positive", "negative"):
                rows.append({"block": block["block"], "unit": unit, "pole": pole,
                             "source_run": block["source_run"]})
    return {"schema": "qwen14_goodfire_pilot_addresses.v1", "snapshot": SNAPSHOT,
            "purpose": "Discovery calibration address selection only", "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center-lookup", action="store_true")
    parser.add_argument("--token-file", type=Path, help="Existing authorized token file")
    args = parser.parse_args()
    checked_dir(OUT, 8*1024**2, operation="14B 图谱对标清单")
    if args.center_lookup:
        document = center_lookup(args.token_file)
        save(OUT / "center-inventory.private.json", document)
        print([(q["filters"]["q"], q["total"]) for q in document["queries"]])
    else:
        document = source_inventory()
        pilot = pilot_addresses(document)
        dest = OUT / "pilot-addresses.json"
        if dest.exists() and json.loads(dest.read_bytes()) != pilot:
            raise ValueError("Existing v1 calibration list differs; keep it and version the new protocol")
        if not dest.exists():
            save(dest, pilot)
        document["pilot_address_sha256"] = file_sha(dest)
        save(OUT / "source-inventory.json", document)
        print(document["verified_source_artifacts"], document["parity_minima"], document["sharding"]["total_shards"])
