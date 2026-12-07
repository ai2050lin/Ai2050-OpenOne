"""Capacity gates, original-run recovery, and online smoke checks for the rebuild."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import json
import re
import shutil
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import GIB, check_write
from deploy.test_archive_client import Client
from shared.dist_protocol.test_archive import file_sha

EARLY_RUN = "record-35018544-7b1b-4897-a434-906dbea9636c"
EARLY_BYTES = 22669309629
DISPLAY_BYTES = 4048669041
PUBLIC_BYTES = 15305122200
FULL_FIELD_BYTES = 42070864048
MODEL = "1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce"
EARLY_MANIFEST_SHA = "c2a1b35d3f3eb0eb72ee4501096758acfdc3fc21d040637d7dce28bddd28bd7f"
EARLY_PLAN_SHA = "48335cbea4b0f749b90a92255fd71586d751a96fa094c20a05a74b60b4e0297f"
PUBLIC_RELEASE = "2026-11-09-082204"
PUBLIC_MANIFEST = "255dbbc6cb029b68e1510af24e589daba66dc201e60221cb5942b2971db723bc"
PUBLIC_DB = "1f397ed03c9399285a67a17f39eea3fd6e516dd86e28474f55ad3a7fe19043ee"
RESULTS = ROOT / "tests/gpt5/result"
EARLY_LOCAL = RESULTS / "routine-work" / EARLY_RUN
EARLY_INDEX = RESULTS / "qwen14_goodfire_early_v2/atlas-index.json"


def read(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def progress(done, total, started, label):
    elapsed = time.monotonic() - started
    print(f"{label} {done}/{total}; elapsed {elapsed:.0f}s; remaining ~{elapsed * (total - done) / max(done, 1):.0f}s",
          flush=True)


def public_snapshot(folder):
    folder = folder.resolve(strict=True)
    manifest = folder / "manifest.json"
    require(file_sha(manifest) == PUBLIC_MANIFEST, "Use the pinned 35B release manifest")
    record = read(manifest)
    require(record["release"] == PUBLIC_RELEASE, "35B release identity mismatch")
    raw = folder / "raw"
    started = time.monotonic()
    entries = record["files"]
    for n,r in enumerate(entries, 1):
        rel = PurePosixPath(r["path"])
        require(not rel.is_absolute() and ".." not in rel.parts, f"Invalid atlas asset {rel}")
        f = raw.joinpath(*rel.parts)
        require(f.resolve(strict=True).is_relative_to(raw) and not f.is_symlink() and f.stat().st_size == r["bytes"]
                and file_sha(f) == r["sha256"], f"35B asset mismatch: {rel}")
        if n == 1 or n % 1000 == 0 or n == len(entries):
            progress(n, len(entries), started, "35B raw assets")
    require(file_sha(folder / "atlas.sqlite") == PUBLIC_DB, "35B SQLite hash differs")
    print(f"35B ready: {folder}", flush=True)


def check_capacity(path, profiles, reserve):
    requested = sum({"early":EARLY_BYTES, "display":DISPLAY_BYTES, "35b":PUBLIC_BYTES, "full-fields":FULL_FIELD_BYTES}[p]
                    for p in set(profiles))
    require(not {"early","full-fields"} <= set(profiles), "Choose early or full-fields for the estimate; their content overlaps")
    volume = shutil.disk_usage(path.resolve(strict=True))
    print(f"volume total={volume.total / GIB:.2f} GiB, free={volume.free / GIB:.2f} GiB, "
          f"new data={requested / GIB:.2f} GiB, requested reserve={reserve:.2f} GiB", flush=True)
    require(volume.free >= requested + reserve*GIB, "The volume cannot hold this restore phase with its selected reserve")


def early_resume(args):
    folder = EARLY_LOCAL.resolve(strict=True)
    manifest = folder / "archive-files.json"
    require(file_sha(manifest) == EARLY_MANIFEST_SHA, "Use the original early-run manifest")
    review = read(RESULTS / "routine" / EARLY_RUN / "review.json")
    require(review["returncode"] == 0 and review["server_run_id"] == EARLY_RUN, "Original runner success is unconfirmed")
    conclusion = read(folder / "conclusion.json")
    require(conclusion["run_id"] == EARLY_RUN and conclusion["model_snapshot"] == MODEL
            and conclusion["technical_gate"] is True, "Original conclusion failed its technical gate")
    index = read(EARLY_INDEX)
    require(index["run_id"] == EARLY_RUN and index["model_snapshot"] == MODEL, "Source inventory differs")
    listed = {f["path"]:f for f in index["archive_files"]}
    files = [f for f in read(manifest)["files"] if f["retention"] != "scratch"]
    identities = {}
    started = time.monotonic()
    for n,f in enumerate(files, 1):
        filename = folder / f["path"]
        require(filename.resolve(strict=True).is_relative_to(folder) and not filename.is_symlink(), "Archive entry leaves source")
        meta = listed[filename.relative_to(ROOT).as_posix()]
        require(filename.stat().st_size == meta["bytes"] and file_sha(filename) == meta["sha256"],
                f"Original object differs: {filename.name}")
        identities[meta["sha256"]] = meta["bytes"]
        if n == 1 or n % 8 == 0 or n == len(files):
            progress(n, len(files), started, "14B frozen archive files")
    require(sum(identities.values()) == EARLY_BYTES and len(identities) == 212, "Archive coverage changed")
    client = Client(args.center, args.token_file)
    run = client.request("/runs/" + EARLY_RUN)
    require(run["plan_sha"] == EARLY_PLAN_SHA and run["plan"]["acquisition"]["model_snapshot"] == MODEL,
            "Registered run or model identity differs")
    if run["archive_state"] == "server_verified":
        ack = client.request("/runs/" + EARLY_RUN + "/receipt?verify=true")
        require(ack["readback_verified"], "Existing receipt does not read back")
        print("Original run already verified", ack["receipt_sha256"], flush=True)
        return
    require(run["state"] == "running" and run["archive_state"] == "pending", "Recover the actual recorded state before submission")
    def object_size(pair):
        digest, size = pair
        req = Request(client.base + "/api/test-archive/objects/" + digest,
                      headers={**client.auth, "Range":"bytes=0-0"})
        try:
            with client.http.open(req, timeout=45) as r:
                if r.status == 206:
                    require(r.headers.get("Content-Range") == f"bytes 0-0/{size}", "Unexpected existing object size")
                else:
                    require(r.status == 200 and r.headers.get("Content-Length") == str(size), "Unexpected existing object response")
            return 0
        except HTTPError as e:
            if e.code != 404:
                raise
            return size
    with ThreadPoolExecutor(max_workers=4) as pool:
        missing = sum(pool.map(object_size, identities.items()))
    require(args.archive_free_bytes >= missing + args.reserve_gib * GIB,
            f"Archive volume needs {missing} remaining bytes plus the selected reserve")
    print(f"Server still needs at most {missing} declared bytes; resuming {EARLY_RUN}", flush=True)
    if args.check_only:
        return
    check_write(folder / "server-receipt.json", 2**20, operation="原始归档回执")
    ack = client.submit(EARLY_RUN, manifest, "completed",
                        "原运行完成 B0–B17 原生采集和工程核对。按原清单补传，保留原始研究和数据边界。")
    require(ack["readback_verified"] and ack["archive_state"] == "server_verified", "Final receipt was not verified")
    print("Original run verified", ack["receipt_sha256"], flush=True)


def online_check(args):
    from deploy.research_ingest_bundle import NoRedirect, endpoint
    from urllib.request import build_opener
    base = endpoint(args.center)
    opener = build_opener(NoRedirect())
    def get(path, **params):
        with opener.open(base + path + ("?" + urlencode(params) if params else ""), timeout=75) as r:
            return json.load(r)
    require(get("/api/health")["service"] == "ai2050-center", "Wrong service")
    atlas = "/api/research/workspace/models/" + MODEL + "/mlp-atlas"
    runs = get(atlas)["runs"]
    for block,unit in ((27,0),(39,17407)):
        r = next((r for r in runs if block in r["blocks"]), None)
        require(r, f"Missing online 14B block {block}")
        data = get(f"{atlas}/{block}/units/{unit}", run=r["run"], revision=r["revision"])
        require(data["block"] == block and data["unit"] == unit, "Wrong 14B address returned")
    if args.require_35b:
        gf = "/api/goodfire-atlas"
        status = get(gf + "/status")
        require(status["available"] and status["release"] == PUBLIC_RELEASE, "35B release unavailable")
        rows = get(gf + "/search", q="apple")["items"]
        require(rows, "35B label search returned no labels")
        card = get(gf + "/cards/" + str(4*2**18 + 1*2**10 + 177*2 + 1))
        require(card["id"] == "L4_E1_N177__neg", "Wrong 35B deep card")
        record = get(gf + "/neurons/4/1/177")
        require(len(record["poles"]) == 2 and record["poles"][1]["card"], "35B pole address or card binding differs")
    if args.require_early:
        client = Client(args.center, args.token_file)
        ack = client.request("/runs/" + EARLY_RUN + "/receipt?verify=true")
        require(ack["readback_verified"] and ack["archive_state"] == "server_verified", "Early archive readback failed")
    print("Requested endpoint checks passed", flush=True)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    capacity = sub.add_parser("space")
    capacity.add_argument("--target", type=Path, required=True)
    capacity.add_argument("--add", action="append", choices=("early","display","35b","full-fields"), required=True)
    capacity.add_argument("--reserve-gib", type=float, default=4)
    pub = sub.add_parser("verify-35b")
    pub.add_argument("--snapshot-dir", type=Path, required=True)
    early = sub.add_parser("resume-early")
    early.add_argument("--archive-free-bytes", type=int, required=True)
    early.add_argument("--reserve-gib", type=float, default=4)
    early.add_argument("--check-only", action="store_true")
    online = sub.add_parser("verify-online")
    online.add_argument("--require-early", action="store_true")
    online.add_argument("--require-35b", action="store_true")
    for step in early,online:
        step.add_argument("--center", default="https://server.ai2050.com")
        step.add_argument("--token-file", type=Path)
    args = p.parse_args()
    if hasattr(args,"reserve_gib"):
        require(args.reserve_gib >= 0.25, "Choose a reserve of at least 0.25 GiB")
    if args.command == "space":
        check_capacity(args.target,args.add,args.reserve_gib)
    elif args.command == "verify-35b":
        public_snapshot(args.snapshot_dir)
    elif args.command == "resume-early":
        early_resume(args)
    else:
        online_check(args)


if __name__ == "__main__":
    try:
        cli()
    except (ValueError,OSError,RuntimeError) as e:
        raise SystemExit(str(e)) from None
