"""C18-GLM9 six-segment chain driver: search -> freeze -> smoke -> rehearsal -> launch -> readback.
Mirrors run_c12glm_chain.py pattern; state file allows segment skip after manual repair."""
import json, subprocess, sys, time
from pathlib import Path

REPO = Path(r"D:/AI2050/Ai2050-OpenOne")
PY = REPO / ".venv/Scripts/python.exe"
SCRIPT = REPO / "tests/gpt5/unaided_colour_c19_glm9_subband.py"
T = REPO / "tests/gpt5_temp"
STATE = T / "chain_c19glm_state.json"
LOG = T / "chain_c19glm_driver.log"

SEGMENTS = [
    ("search", "chain_c19glm_search_out.txt"),
    ("freeze", "chain_c19glm_freeze_out.txt"),
    ("smoke", "chain_c19glm_smoke_out.txt"),
    ("rehearsal", "chain_c19glm_rehearsal_out.txt"),
    ("launch", "chain_c19glm_launch_out.txt"),
    ("readback", "chain_c19glm_readback_out.txt"),
]

def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)

state = {}
if STATE.exists():
    state = json.loads(STATE.read_text(encoding="utf-8")).get("c19glm", {})

gpu_free = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
log(f"c19glm: GPU used {gpu_free}")

for name, outf in SEGMENTS:
    if state.get(name) == "ok":
        log(f"c19glm:{name} skip (state ok)")
        continue
    log(f"c19glm:{name} start -> {outf}")
    out_path = T / outf
    t0 = time.monotonic()
    with open(out_path, "w", encoding="utf-8") as f:
        r = subprocess.run([str(PY), "-B", "-u", "-X", "utf8", str(SCRIPT), name],
                           stdout=f, stderr=subprocess.STDOUT, timeout=36000)
    el = time.monotonic() - t0
    if r.returncode != 0:
        log(f"c19glm:{name} FAIL rc={r.returncode} ({el:.1f}s); tail: " +
            "\n".join(out_path.read_text(encoding="utf-8").splitlines()[-8:]))
        state[name] = "fail"
        STATE.write_text(json.dumps({"c19glm": state}, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.exit(1)
    state[name] = "ok"
    STATE.write_text(json.dumps({"c19glm": state}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"c19glm:{name} ok ({el:.1f}s)")

log("c19glm: === CHAIN COMPLETE ===")
