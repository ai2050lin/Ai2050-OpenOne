"""Audit NIH Object Colors Statistics as a possible real-image color source.

Only official webpage metadata and link accessibility were checked. No images,
masks, or model activations were downloaded or processed.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/gpt5/result/nei_object_color_access_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
audit = {
    "schema": "nei_object_color_access_audit.v1",
    "source_url": "https://neidatacommons.nei.nih.gov/perception-cognition-and-action/object-color-statistics",
    "official_facts": {
        "image_count": 20840,
        "original_images": {"archive_size": "408 MB", "format": "jpg", "origin": "collected by Microsoft Research Asia; downloaded from Internet"},
        "foreground_masks": {"archive_size": "120 MB", "format": "tiff", "annotation": "hand-segmented foreground objects"},
        "object_info": {"archive_size": "850 KB", "rows": 20840,
                        "fields": ["original image filename", "mask filename", "text object label(s)", "natural/manmade group"]},
        "named_color_labels": False,
        "image_copyright": "NIH page explicitly does not assert copyright of the original images",
    },
    "research_fit": {
        "could_estimate_from_masked_pixels": "empirical image color prevalence, if images/masks are obtained with rights resolved",
        "human_typical_color_truth": False,
        "object_color_memory_truth": False,
        "independent_of_visual_genome": True,
        "family_capacity": "unknown; object label file not retrieved",
        "qualification": "not_qualified_yet; potential physical-image comparator only",
    },
    "access": {
        "official_landing_page_readable": True,
        "object_info_link_attempted": True,
        "archive_downloaded": False,
        "reason": "public archive link could not be opened through approved browser/network path; local DNS access also failed in prior attempt",
        "center_dedup": json.loads((OUT / "centre-dedup.json").read_text(encoding="utf-8")),
    },
    "execution": {"model_forward": False, "gpu_seconds": 0, "lockbox_access": False,
                  "images_or_masks_downloaded": False},
}
(OUT / "source-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(OUT / "case_results.jsonl").write_text(json.dumps({
    "case_id": "nei-object-color-image-source", "status": audit["research_fit"]["qualification"],
    "image_count": 20840, "named_color_labels": False, "model_forward": False,
}, ensure_ascii=False) + "\n", encoding="utf-8")
(OUT / "execution.log").write_text(
    "Official NEI resource page read successfully.\n"
    "Object Info archive link was inspected; no files were downloaded. Original images are 408 MB, masks 120 MB, metadata 850 KB.\n"
    "Metadata contains filenames, image labels and natural/manmade flag, not named color judgments.\n"
    "Original image copyright is explicitly not asserted by the NEI page.\n"
    "Center dedup connection failed before response. No Qwen/GPU/lockbox activity.\n", encoding="utf-8")
print(json.dumps({"output": str(OUT / "source-audit.json"),
                  "qualification": audit["research_fit"]["qualification"], "gpu_seconds": 0}, ensure_ascii=False))
