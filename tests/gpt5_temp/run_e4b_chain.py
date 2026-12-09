"""E4b chain driver: runs C15-GLM then C16-GLM six-segment chains sequentially (GPU serial).
Mirrors run_c12glm_chain.py; per-experiment state files allow segment skip after manual repair."""
import json, subprocess, sys, time
from pathlib import Path

REPO = Path(r"D:/AI2050/Ai2050-OpenOne")
PY = REPO / ".venv/Scripts/python.exe"
T = REPO / "tests/gpt5_temp"

EXPS = [
    dict(tag="c15glm", script="unaided_colour_c15_glm9_chain.py"),
    dict(tag="c16glm", script="unaided_colour_c16_glm9_langkey.py"),
]
SEGMENTS = ["search", "freeze", "smoke", "rehearsal", "launch", "readback"]

def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(T / "chain_e4b_driver.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)

log("e4b: chain driver start (C15 -> C16 serial)")

for exp in EXPS:
    tag = exp["tag"]
    script = REPO / "tests/gpt5" / exp["script"]
    state_path = T / f"chain_{tag}_state.json"
    state = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8")).get(tag, {})
    log(f"{tag}: === experiment start ({exp['script']}) ===")
    failed = False
    for name in SEGMENTS:
        if state.get(name) == "ok":
            log(f"{tag}:{name} skip (state ok)")
            continue
        outf = T / f"chain_{tag}_{name}_out.txt"
        log(f"{tag}:{name} start -> {outf.name}")
        t0 = time.monotonic()
        with open(outf, "w", encoding="utf-8") as f:
            try:
                r = subprocess.run([str(PY), "-B", "-u", "-X", "utf8", str(script), name],
                                   stdout=f, stderr=subprocess.STDOUT, timeout=36000)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = -9
        el = time.monotonic() - t0
        if rc != 0:
            tail = "\n".join(outf.read_text(encoding="utf-8").splitlines()[-8:])
            log(f"{tag}:{name} FAIL rc={rc} ({el:.1f}s); tail:\n{tail}")
            state[name] = "fail"
            failed = True
            break
        state[name] = "ok"
        state_path.write_text(json.dumps({tag: state}, ensure_ascii=False), encoding="utf-8")
        log(f"{tag}:{name} ok ({el:.1f}s)")
    if not failed:
        log(f"{tag}: === EXPERIMENT COMPLETE ===")
    else:
        log(f"{tag}: === FAILED, stopping chain ===")
        sys.exit(1)

log("e4b: ALL COMPLETE")
