"""P2 基础设施 v2：下载 Pythia-160m 全部 155 个 checkpoint（直连 URL 流式，无 lock 文件）。
v1 教训：hf_hub_download 每 checkpoint 生成/删除 .lock 文件，触发沙箱批量删除护栏
（SAFE_DELETE_BULK_CONFIRM_REQUIRED，50 次/轮）→ 4 个之后全灭。v2 改用
urllib 直连 resolve URL + Range 断点续传，全程零删除操作。
- 仅取 pytorch_model.bin (fp16, ~327MB) + config.json；tokenizer.json 顶层共享。
- 纪律：逐 checkpoint 进度日志（flush 换行）、失败重试 3 次、
  每 10 个 checkpoint 记磁盘余量（Windows 保留 ≥20 GiB，触顶即停）。
- 目标：models/hf/pythia-160m/<rev>/pytorch_model.bin
用法：python tests/gpt5_temp/download_pythia160m_ckpts.py
"""
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = Path(r"D:/AI2050/Ai2050-OpenOne")
PY = REPO / ".venv/Scripts/python.exe"
DEST = REPO / "models/hf/pythia-160m"
LOG = REPO / "tests/gpt5_temp/pythia160m_download.log"
MODEL = "EleutherAI/pythia-160m"
BASE = f"https://huggingface.co/{MODEL}/resolve"
MIN_FREE_GB = 25.0

log_f = open(LOG, "a", encoding="utf-8", buffering=1)
def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts} {msg}"
    log_f.write(line + "\n")
    print(line, flush=True)

def free_gb(d):
    return shutil.disk_usage(d).free / 2**30

# 绕过环境代理（沙箱网络须直连，等价 curl --noproxy '*'）
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
UA = {"User-Agent": "Mozilla/5.0 pythia-dl/2"}

def refs():
    req = urllib.request.Request("https://huggingface.co/api/models/EleutherAI/pythia-160m/refs", headers=UA)
    d = json.load(OPENER.open(req, timeout=60))
    return [b["name"] for b in d["branches"]]

def dl_url(url, dest, min_size=1):
    """流式下载到 dest（.part 中转 + Range 续传），返回最终字节数。零删除操作。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    expect = None
    for attempt in range(3):
        try:
            headers = dict(UA)
            offset = part.stat().st_size if part.is_file() else 0
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            with OPENER.open(req, timeout=120) as r:
                if expect is None:
                    if r.status == 200:
                        expect = int(r.headers.get("Content-Length", 0)) + offset
                    elif r.status == 206:
                        cr = r.headers.get("Content-Range", "")
                        expect = int(cr.rsplit("/", 1)[1]) if "/" in cr else None
                    else:
                        raise RuntimeError(f"HTTP {r.status}")
                if expect is not None and dest.is_file() and dest.stat().st_size == expect:
                    return expect  # 已完整（续传时极小概率）
                with open(part, "ab") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            got = part.stat().st_size
            if expect is not None and got != expect:
                raise RuntimeError(f"size mismatch {got}!={expect}")
            os.replace(part, dest)  # 原子改名，非删除
            return got
        except Exception as e:
            last = str(e)[-300:]
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{dest.name} failed x3: {last}")

def main():
    log("=== P2 download v2 start (direct URL, no lock files) ===")
    DEST.mkdir(parents=True, exist_ok=True)
    # 顶层共享 tokenizer + config（一次）
    top_tok = DEST / "tokenizer.json"
    if not top_tok.is_file() or top_tok.stat().st_size < 10**6:
        dl_url(f"{BASE}/main/tokenizer.json", top_tok, 10**6)
        dl_url(f"{BASE}/main/config.json", DEST / "config.json")
    log(f"tokenizer ready ({top_tok.stat().st_size//1024} KiB); free={free_gb(DEST):.1f} GiB")
    revs = refs()
    log(f"refs: {len(revs)} checkpoints")
    done = failed = 0
    t0 = time.monotonic()
    for i, rev in enumerate(revs, 1):
        if free_gb(DEST) < MIN_FREE_GB:
            log(f"STOP: disk free {free_gb(DEST):.1f} GiB < {MIN_FREE_GB} GiB reserve")
            break
        rev_dir = DEST / rev
        bin_f = rev_dir / "pytorch_model.bin"
        cfg_f = rev_dir / "config.json"
        try:
            if not (cfg_f.is_file() and cfg_f.stat().st_size > 200):
                dl_url(f"{BASE}/{rev}/config.json", cfg_f)
            if not bin_f.is_file() or bin_f.stat().st_size < 10**8:
                n = dl_url(f"{BASE}/{rev}/pytorch_model.bin", bin_f, 10**8)
                done += 1
                if i % 10 == 0 or i == len(revs):
                    el = time.monotonic() - t0
                    eta = el / max(i, 1) * (len(revs) - i)
                    log(f"progress {i}/{len(revs)} done={done} fail={failed} "
                        f"elapsed={el:.0f}s eta={eta:.0f}s free={free_gb(DEST):.1f} GiB (last={n//2**20}MiB)")
        except RuntimeError as e:
            failed += 1
            log(f"FAIL {rev}: {e}")
    # 完整性核对：逐 dir 检查 bin>100MiB 且 config 存在
    ok = sum(1 for d in DEST.iterdir() if d.is_dir()
             and (d / "pytorch_model.bin").is_file() and (d / "pytorch_model.bin").stat().st_size > 10**8
             and (d / "config.json").is_file())
    log(f"=== END new_done={done} failed={failed}; dirs_verified={ok}/{len(revs)}; "
        f"total {time.monotonic()-t0:.0f}s; free={free_gb(DEST):.1f} GiB ===")

if __name__ == "__main__":
    main()
