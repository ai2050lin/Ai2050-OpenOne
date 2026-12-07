import os
import re
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
os.environ["PYTHONIOENCODING"] = "utf-8"
title = "独立人类物体特征规范的颜色证据资格审计"
python = sys.executable
result = subprocess.run([python, str(root / "tools/memo_phase.py"), "next", "--title", title,
                         "--target", "gpt5"], cwd=root, capture_output=True, text=True,
                        encoding="utf-8", check=True)
print(result.stdout.strip())
match = re.search(r'"phase"\s*:\s*(\d+)', result.stdout)
if not match:
    raise SystemExit("could not parse reserved phase number")
phase = match.group(1)
subprocess.run([python, str(root / "tools/memo_phase.py"), "append", "--phase", phase,
                "--body", str(root / "tests/gpt5_temp/objectmemory_phase_body.md"),
                "--target", "gpt5", "--title", title, "--no-stub"], cwd=root, check=True)
print(f"APPENDED_PHASE={phase}")
