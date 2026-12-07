"""Audit ObjectMemory feature norms as a possible independent color source.

Source-level only. No data matrix was downloaded, no model was run, and no
historical or lockbox samples were read.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/gpt5/result/objectmemory_colour_norm_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
audit = {
    "schema": "objectmemory_color_norm_source_audit.v1",
    "sources": {
        "paper": "https://link.springer.com/article/10.3758/s13421-020-01130-5",
        "repository": "https://github.com/ElectricDinoLab/ObjectMemory",
        "data_directory": "https://github.com/ElectricDinoLab/ObjectMemory/tree/master/ObjMemData",
    },
    "reported_scope": {
        "object_concepts": 995,
        "semantic_features": 5520,
        "categories": 29,
        "norming_participants": 566,
        "feature_collection": "participants saw an object image and supplied five unique semantic features",
    },
    "qualification": {
        "dedicated_color_question": False,
        "named_color_distribution_confirmed": False,
        "item_level_color_coverage": "unknown; feature matrix not retrieved",
        "license_for_norm_data": "not confirmed from inspected repository landing page",
        "center_dedup": "failed_before_response; see source-access.json",
        "independent_unseen_family_count": None,
        "status": "candidate_only; cannot qualify as a color truth set or independent confirmation yet",
    },
    "network_access": {
        "raw_github_host": "raw.githubusercontent.com",
        "attempt": "curl from project environment",
        "outcome": "DNS resolution failed",
        "downloaded_bytes": 0,
    },
    "limits": [
        "The feature norming task is open-ended, so color may be omitted even for familiar objects.",
        "Presence of a color feature would indicate salience/mention frequency, not a full typical-color distribution.",
        "The paper states overlap with existing CSLB concepts; exact item-level deduplication is still required.",
    ],
    "execution": {"model_forward": False, "gpu_seconds": 0, "lockbox_access": False},
}
(OUT / "source-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(OUT / "source-access.json").write_text(json.dumps({
    "center_dedup_state": "connection_failed",
    "center_error": "archive connection failed; local data retained",
    "source_file_request": "https://raw.githubusercontent.com/ElectricDinoLab/ObjectMemory/master/ObjMemData/featurematrix.csv",
    "source_file_state": "dns_resolution_failed",
    "downloaded_bytes": 0,
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(OUT / "case_results.jsonl").write_text(
    json.dumps({"case_id": "objectmemory-independent-color-source", "status": "candidate_only",
                "item_color_coverage": "unknown", "model_forward": False}, ensure_ascii=False) + "\n",
    encoding="utf-8")
(OUT / "execution.log").write_text(
    "Source audit only; no model/GPU/lockbox access.\n"
    "Paper/repository metadata indicate 995 object concepts, 5,520 human-generated features, 29 categories, 566 norming participants.\n"
    "No dedicated color prompt or named-color distribution confirmed. Public raw GitHub file request failed at DNS resolution; zero bytes downloaded.\n"
    "Center dedup client failed before response; no server run or archive receipt.\n", encoding="utf-8")
print(json.dumps({"output": str(OUT / "source-audit.json"), "status": audit["qualification"]["status"],
                  "gpu_seconds": 0}, ensure_ascii=False))
