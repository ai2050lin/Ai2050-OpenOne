"""Run the frozen B39 placement discovery in the GPT5 suite, reusing its exact material."""
from pathlib import Path
import shutil
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "deploy/storage_policy.json").is_file())
sys.path[:0] = [str(ROOT / "tests/glm5"), str(ROOT)]
import color_b39_draft_dose as source

ENTRY = ROOT / "tests/gpt5/color_b39_position_dose.py"
OUT = ENTRY.parent / "result/color_b39_draft_dose_v1"
ORIGINAL_PLAN = "76f10b5fdd9dd34cf0f231668b16c96091ff55e8f1fc50d897390eeee34dafea"


def versions():
    return source.versions() | {ENTRY.relative_to(ROOT).as_posix(): source.file_sha(ENTRY)}


def prepare():
    plan = source.read(source.OUT / "plan.json")
    questions = source.OUT / "questions.jsonl"
    if (source.digest(plan) != ORIGINAL_PLAN or source.file_sha(questions) != plan["dataset"]["content_sha256"]
            or source.versions() != plan["analysis"]["selection"]["source_files"]):
        raise ValueError("The original frozen inputs or code have changed")
    source.checked_dir(OUT, 2 * 2**30, operation="B39 同剂量实验冻结材料")
    target = OUT / questions.name
    if target.exists() and source.file_sha(target) != source.file_sha(questions):
        raise ValueError("A different material set already exists in the destination")
    if not target.exists():
        shutil.copyfile(questions, target)
    code = versions()
    selection = plan["analysis"]["selection"] | {"source_files": code}
    entry_hash = source.file_sha(ENTRY)
    updated = plan | {
        "entrypoint_sha256": entry_hash,
        "acquisition": plan["acquisition"] | {"entrypoint_sha256": entry_hash, "code_sha256": source.digest(code)},
        "analysis": plan["analysis"] | {"selection": selection, "scoring_sha256": source.digest(selection),
                                        "code_sha256": source.digest(code)},
    }
    source.validate_plan(updated)
    source.save(OUT / "plan.json", updated)
    print("frozen", updated["dataset"]["case_count"], source.digest(updated), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["collect"]:
        source.study.collect(frames=source.PANELS, version_fn=versions, reuse=source.direct.reuse,
                             intervene=source.dose_arms, finish=source.finish)
    else:
        raise SystemExit("expected prepare or collect")
