import os
import re
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
os.environ["PYTHONIOENCODING"] = "utf-8"
title = "ViComTe 颜色来源独立性与新家族资格审计"
python = sys.executable
next_result = subprocess.run(
    [python, str(root / "tools/memo_phase.py"), "next", "--title", title, "--target", "gpt5"],
    cwd=root, capture_output=True, text=True, encoding="utf-8", check=True,
)
print(next_result.stdout.strip())
match = re.search(r"(?:Phase\s*)?(\d+)", next_result.stdout)
if not match:
    raise SystemExit("could not parse phase number from memo_phase.py next output")
phase = match.group(1)
subprocess.run(
    [python, str(root / "tools/memo_phase.py"), "append", "--phase", phase,
     "--body", str(root / "tests/gpt5_temp/vicomte_phase_body.md"),
     "--target", "gpt5", "--title", title, "--no-stub"],
    cwd=root, check=True,
)
print(f"APPENDED_PHASE={phase}")
