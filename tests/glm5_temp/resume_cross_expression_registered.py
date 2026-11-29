"""Run the already-registered pilot with the routine runner's resume route."""

import json
import os
from pathlib import Path
import shutil
import sys
from argparse import Namespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/glm5")]
from deploy.storage_policy import checked_dir, storage_dir
from deploy.test_archive_client import Client, save
from run_routine_test import run
from shared.dist_protocol.test_archive import digest


class DesktopRegistration:
    """Read the observed center registration. Submission still uses official Client."""

    def __init__(self, observation, token_file):
        self.observation = observation
        self.token_file = token_file

    def start(self, preflight, run_id, decision, reason, source_run_id):
        entry = self.observation
        if (entry["id"], entry["preflight_id"], entry["decision"], entry["reason"], entry["plan_sha256"]) != (
            run_id, preflight["preflight_id"], decision, reason, preflight["plan_sha256"]
        ) or source_run_id:
            raise ValueError("Local launch does not match the observed desktop registration")
        return entry

    def submit(self, *args):
        try:
            client = Client(token_file=self.token_file)
        except ValueError as error:
            raise ValueError("Center registration verified in desktop; private CLI upload pending authorized session") from error
        return client.submit(*args)


def main():
    flags = {"--v2", "--v3", "--holdout"}
    selected = set(sys.argv[1:]) & flags
    if len(selected) > 1:
        raise ValueError("choose one registered acquisition")
    flag = next(iter(selected), "")
    version, entry = {
        "": ("v1", "cross_expression_pilot"),
        "--v2": ("v2", "cross_expression_v2"),
        "--v3": ("v3", "cross_expression_v3"),
        "--holdout": ("v3_holdout", "cross_expression_v3_predict"),
    }[flag]
    leaf = f"cross_expression_14b_{version}"
    output = ROOT / "tests/glm5/result" / leaf
    get = lambda filename: json.loads((output / filename).read_bytes())
    observed = get("desktop-registration.json")
    preflight = get("center-preflight.json")
    plan = get("pilot-plan.json")
    exact_reasons = {"same_acquisition_key", "same_analysis_key"}
    if preflight["plan_sha256"] != digest(plan) or any(
        exact_reasons.intersection(r["reasons"]) for r in preflight["matches"]
    ):
        raise ValueError("Preflight does not bind to the plan or requires an exact-duplicate check")
    os.environ["AI2050_STORAGE_ROOT"] = str(ROOT / "tests/glm5_temp" / leaf)
    script = ROOT / "tests/glm5" / f"{entry}.py"
    questions = output / "pilot-questions.jsonl"
    name = observed["id"]
    peak = plan["analysis"]["selection"]["storage_gib"] if flag == "--holdout" else (4 if flag == "--v3" else 3)
    work = checked_dir(storage_dir("scratch", "routine", name), peak * 2**30, operation="Registered pilot scratch")
    record = checked_dir(ROOT / "tests/glm5/result/routine" / name, 10 * 2**20, operation="Registered pilot record")
    if (work / "output.log").exists():
        raise FileExistsError("The registered model child already ran; inspect its artifacts")
    shutil.copyfile(script, record / "test.py")
    shutil.copyfile(questions, record / "questions.jsonl")
    save(record / "preflight.json", preflight)
    save(record / "protocol.json", plan)
    save(record / "review.json", {"scratch": str(work), "server_run_id": name,
                                  "script": str(script.relative_to(ROOT))})
    token_args = [arg for arg in sys.argv[1:] if arg not in flags]
    token_file = Path(token_args[0]) if token_args else None
    args = Namespace(script=script, questions=questions, archive_plan=output / "pilot-plan.json",
                     peak_gib=float(peak), script_args=["collect"], seed=None, model_snapshot=None,
                     tokenizer_sha256=None, archive_decision=observed["decision"],
                     archive_reason=observed["reason"], archive_source_run_id="")
    return run(args, archive_client=DesktopRegistration(observed, token_file), registered_record=record)


if __name__ == "__main__":
    raise SystemExit(main())
