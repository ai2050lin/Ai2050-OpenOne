"""Rerun the seven cited engineering suites in separate local processes."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir

OUT = checked_dir(ROOT / "tests/gpt5/result/project_review_recheck_20261130", 250 * 1024**2)
modules = [
    "tests.glm5.test_fleet_service", "tests.glm5.test_center_release_package",
    "tests.gpt5.test_center_data_catalog", "tests.gpt5.test_project_status",
    "tests.gpt5.test_prospective_evidence", "tests.gpt5.test_routine_progress_log",
    "tests.gpt5.test_b39_run_ownership",
]
results = []
with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="local-") as temp:
    work = Path(temp)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AI2050_")}
    env.update(TEMP=temp, TMP=temp, TMPDIR=temp, AI2050_DIST_DIR=str(work/"dist"),
               AI2050_NATIVE_DIR=str(work/"native"), AI2050_RESEARCH_DIR=str(work/"research"),
               AI2050_PROJECT_STATUS_TEST_DIR=str(work/"status"), AI2050_SNAPSHOT_DISABLE="1",
               AI2050_DIST_ADMIN_TOKEN="isolated-audit", AI2050_DEV="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for module in modules:
        log = OUT / (module.rsplit(".", 1)[1] + ".log")
        cmd = [sys.executable, "-B", "-u", "-X", "utf8", "-m", "unittest", "-v", module]
        with log.open("w", encoding="utf-8") as f:
            p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        lines = log.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"Ran (\d+) tests? in", lines)
        results.append(dict(module=module, command=cmd, exit=p.returncode,
                            tests=int(match[1]) if match else None,
                            ok=p.returncode == 0 and bool(re.search(r"^OK\s*$", lines, re.M)),
                            finished=datetime.now().astimezone().isoformat()))
        print(module, results[-1]["tests"], results[-1]["ok"], flush=True)
        (OUT/"tests.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
sys.exit(int(not all(r["ok"] for r in results)))
