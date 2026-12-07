"""Record a source-level qualification audit for ViComTe.

This audit uses the published dataset paper and repository metadata plus the
project's already archived Visual Genome family-capacity audit. It performs
no model forward, prompt generation, image access, or lockbox access.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/gpt5/result/vicomte_source_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)

protocol = {
    "schema": "vicomte_source_audit_protocol.v1",
    "method": "vicomte-grounded-color-distribution-dedup.v1",
    "frozen_scope": "Paper/repository metadata and existing Visual Genome family-audit only; no new model prompts, image decoding, forward, activations, intervention, or lockbox access.",
    "qualification_gate": {"unseen_families_min": 64, "same_class_different_color_pairs_min": 24,
                            "independent_truth_source": True},
    "decision_rule": "Do not qualify a derived re-aggregation of an already studied source as independent confirmation; apply prior strict family audit without relaxing thresholds.",
    "input_artifact": "tests/gpt5/result/vg_new_family_color_prediction_v1/material-candidate-audit.json",
}
(OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

audit = {
    "schema": "vicomte_source_qualification.v1",
    "source": {
        "paper": "https://aclanthology.org/2022.naacl-main.390/",
        "paper_pdf": "https://aclanthology.org/anthology-files/pdf/naacl/2022.naacl-main.390.pdf",
        "author_repository": "https://github.com/ChenyuHeidiZhang/VL-commonsense",
        "repository_license": "MIT (repository code; not a blanket license for Visual Genome source annotations)",
        "annotation_provenance": "Visual Genome attributes; paper states CC-BY 4.0",
    },
    "published_scope": {
        "all_property_subjects_approx": 5000,
        "color_classes": 12,
        "color_subjects": 355,
        "color_subject_attribute_pairs": 2877,
        "color_frequency_threshold": 5,
        "groups": {"single": 131, "multi": 136, "any": 88},
        "grouping_rule": "SINGLE top attribute >80%; MULTI top four >90%; remainder ANY",
    },
    "scientific_limits": [
        "Color counts are mined from Visual Genome scene/image annotations, not a fresh human typical-color survey.",
        "The 5000+ subject headline pools five property types; it is not the color-family count.",
        "Source is not independent of the project's existing Visual Genome archive and prior model families.",
        "Thresholding and canonicalization can discard rare colors and conflate part-, scene-, and object-level variation.",
    ],
    "project_reuse_check": {
        "existing_visual_genome_research": True,
        "existing_strict_unseen_family_audit": "tests/gpt5/result/vg_new_family_color_prediction_v1/material-candidate-audit.json",
        "strict_audit_eligible_families": 1,
        "required_families": 64,
        "required_same_class_different_color_controls": 24,
        "qualification": "not_qualified_for_independent_lockbox_or_new_family_confirmation",
        "useful_remaining_role": "distributional replication / source-method comparison only, after item-level deduplication",
    },
    "center_dedup": json.loads((OUT / "centre-dedup.json").read_text(encoding="utf-8")),
    "execution": {
        "model_forward": False,
        "gpu_seconds": 0,
        "lockbox_access": False,
        "external_participation": False,
    },
}
raw = json.dumps(audit, ensure_ascii=False, indent=2).encode("utf-8")
(OUT / "source-audit.json").write_bytes(raw)
(OUT / "case_results.jsonl").write_text(
    json.dumps({"case_id": "vicomte-color-source", "status": audit["project_reuse_check"]["qualification"],
                "eligible_new_families": 1, "required_new_families": 64,
                "model_forward": False}, ensure_ascii=False) + "\n", encoding="utf-8")
(OUT / "questions.jsonl").write_text("", encoding="utf-8")
repro = {
    "script": "tests/gpt5/vicomte_source_audit.py",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "inputs": ["published ViComTe paper", "author repository metadata",
               "project VG family-capacity audit"],
    "outputs": ["source-audit.json", "case_results.jsonl", "questions.jsonl"],
    "recalculation": "python tests/gpt5/vicomte_source_audit.py",
}
(OUT / "reproducibility.json").write_text(json.dumps(repro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(OUT / "execution.log").write_text(
    "CPU-only source/reuse audit. No model forward; GPU seconds=0; lockboxes untouched.\n"
    "ViComTe color subset: 355 subjects, 2,877 subject-color associations, mined from Visual Genome.\n"
    "Existing strict unseen-family audit: 1 eligible family versus frozen gate 64; not qualified.\n"
    "Center dedup request failed before response; local data retained; no server run or archive receipt.\n",
    encoding="utf-8",
)
print(json.dumps({"source_audit": str(OUT / "source-audit.json"),
                  "qualification": audit["project_reuse_check"]["qualification"],
                  "eligible_families": 1, "gpu_seconds": 0}, ensure_ascii=False))
