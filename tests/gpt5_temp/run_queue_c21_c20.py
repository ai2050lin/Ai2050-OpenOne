"""Sequential queue: C21 chain -> C20 chain (one GPU, no races). Each chain driver
has its own state file for segment-skip recovery."""
import subprocess, sys, time
from pathlib import Path

REPO = Path(r"D:/AI2050/Ai2050-OpenOne")
PY = REPO / ".venv/Scripts/python.exe"
T = REPO / "tests/gpt5_temp"
LOG = T / "queue_c21_c20.log"

def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)

for name in ("run_c21glm_chain.py", "run_c20glm_chain.py"):
    log(f"queue: start {name}")
    r = subprocess.run([str(PY), "-u", "-X", "utf8", str(T / name)])
    log(f"queue: {name} rc={r.returncode}")
    if r.returncode != 0:
        log("queue: abort (chain failed; fix and relaunch with state skip)")
        sys.exit(1)
log("queue: === QUEUE COMPLETE ===")
