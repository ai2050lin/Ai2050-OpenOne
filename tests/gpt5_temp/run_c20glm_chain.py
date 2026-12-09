"""C18-GLM9 six-segment chain driver: search -> freeze -> smoke -> rehearsal -> launch -> readback.
Mirrors run_c12glm_chain.py pattern; state file allows segment skip after manual repair."""
import json, subprocess, sys, time
from pathlib import Path

REPO = Path(r"D:/AI2050/Ai2050-OpenOne")
PY = REPO / ".venv/Scripts/python.exe"
SCRIPT = REPO / "tests/gpt5/unaided_colour_c20_glm9_kvsplit.py"
T = REPO / "tests/gpt5_temp"
STATE = T / "chain_c20glm_state.json"
LOG = T / "chain_c20glm_driver.log"

SEGMENTS = [
    ("search", "chain_c20glm_search_out.txt"),
    ("freeze", "chain_c20glm_freeze_out.txt"),
    ("smoke", "chain_c20glm_smoke_out.txt"),
    ("rehearsal", "chain_c20glm_rehearsal_out.txt"),
    ("launch", "chain_c20glm_launch_out.txt"),
    ("readback", "chain_c20glm_readback_out.txt"),
]

def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)

state = {}
if STATE.exists():
    state = json.loads(STATE.read_text(encoding="utf-8")).get("c20glm", {})

def gpu_used():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split()[0])
    except Exception:
        return -1

# 等待前导：C21 链未完（log 无 COMPLETE/FAIL 标记）时不占卡（上限 100 分钟）
C21LOG = T / "chain_c21glm_driver.log"
for i in range(100):
    txt = C21LOG.read_text(encoding="utf-8") if C21LOG.exists() else ""
    c21_busy = ("CHAIN COMPLETE" not in txt) and ("FAIL" not in txt)
    used = gpu_used()
    if not c21_busy and 0 <= used < 2000:
        break
    if i % 10 == 0:
        log(f"c20glm: waiting (c21_busy={c21_busy}, gpu {used} MiB, round {i})")
    time.sleep(60)
log(f"c20glm: proceed (gpu {gpu_used()} MiB)")

gpu_free = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
log(f"c20glm: GPU used {gpu_free}")

for name, outf in SEGMENTS:
    if state.get(name) == "ok":
        log(f"c20glm:{name} skip (state ok)")
        continue
    log(f"c20glm:{name} start -> {outf}")
    out_path = T / outf
    t0 = time.monotonic()
    with open(out_path, "w", encoding="utf-8") as f:
        r = subprocess.run([str(PY), "-B", "-u", "-X", "utf8", str(SCRIPT), name],
                           stdout=f, stderr=subprocess.STDOUT, timeout=36000)
    el = time.monotonic() - t0
    if r.returncode != 0:
        log(f"c20glm:{name} FAIL rc={r.returncode} ({el:.1f}s); tail: " +
            "\n".join(out_path.read_text(encoding="utf-8").splitlines()[-8:]))
        state[name] = "fail"
        STATE.write_text(json.dumps({"c20glm": state}, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.exit(1)
    state[name] = "ok"
    STATE.write_text(json.dumps({"c20glm": state}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"c20glm:{name} ok ({el:.1f}s)")

log("c20glm: === CHAIN COMPLETE ===")
