"""Fetch the public Goodfire all-labels release, or build its local SQLite index."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import GIB, check_write, checked_dir

PAGE = "https://www.goodfire.com/research/public_neuron_atlas/all_labels"
VERSION = "2026-11-09-082204"
BASE = f"https://static.goodfire.ai/neuron-atlas/{VERSION}/"
EXPLORER = BASE + "label_atlas-all-labels-v12.html"
DATA = ROOT / "data/external/goodfire_neuron_atlas" / VERSION
RAW = DATA / "raw"
REPORTS = ROOT / "tests/gpt5/result/goodfire_public_neuron_atlas"
ATLAS = "label_atlas_data/"
SEARCH = [ATLAS + f"search/b{k}.bin" for k in range(1024)]
LEDGER = REPORTS / "downloaded.jsonl"
TLS = threading.local()


def read_json(path):
    return json.loads(path.read_bytes())


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def progress(message):
    line = f"{stamp()} {message}"
    print(line, flush=True)
    with (REPORTS / "progress.log").open("a", encoding="utf-8") as log:
        print(line, file=log)


def public_details():
    raw = (RAW / ATLAS / "map/deep-public-v1.bin").read_bytes()
    n, = struct.unpack_from("<I", raw)
    if len(raw) != 4 + 10 * n:
        raise ValueError("Invalid public detail index")
    return struct.unpack_from(f"<{n}I", raw, 4 + 4 * n)


def detail_id(pid):
    sign = "neg" if pid & 1 else "pos"
    return f"L{pid >> 18}_E{pid >> 10 & 255}_N{pid >> 1 & 511}__{sign}"


def sources():
    idx = read_json(RAW / ATLAS / "index.json")
    meta = read_json(RAW / ATLAS / "map/meta.json")
    valid_cells = {f"{i}_{j}" for i in range(32) for j in range(32)}
    if meta["grid"] != 32 or not set(meta["cells"]) <= valid_cells:
        raise ValueError("Unexpected cell identifiers in public map manifest")
    if len(idx["grid"]) != 40 or any(len(row) != 256 for row in idx["grid"]):
        raise ValueError("Unexpected expert grid dimensions in this release")
    cells = [ATLAS + f"map/cells/c{key}.bin" for key in meta["cells"]]
    experts = [ATLAS + f"experts/L{l}_E{e}.json" for l, row in enumerate(idx["grid"])
               for e, entry in enumerate(row) if entry]
    details = [f"ns11_pages/data/{detail_id(p)}.json" for p in public_details()]
    return cells + experts + details + SEARCH


def fetch(rel, previous):
    import requests

    dest = RAW / rel
    if previous and dest.is_file() and dest.stat().st_size == previous["bytes"]:
        with dest.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() == previous["sha256"]:
                return previous
    if not hasattr(TLS, "session"):
        TLS.session = requests.Session()
        TLS.session.headers["User-Agent"] = "Ai2050-OpenOne/1 public-neuron-atlas research import"
    for attempt in range(5):
        try:
            with TLS.session.get(BASE + rel, timeout=(12, 75)) as response:
                response.raise_for_status()
                body = response.content
                if rel.endswith(".json") and not body.lstrip().startswith(b"{"):
                    raise ValueError(f"Expected a JSON object at {rel}")
                if "/search/" in rel:
                    header, = struct.unpack_from("<I", body)
                    if header > len(body) - 4 or not isinstance(json.loads(body[4:4 + header]), dict):
                        raise ValueError(f"Invalid search bucket at {rel}")
                elif rel.endswith(".bin"):
                    n, = struct.unpack_from("<I", body)
                    if len(body) != 4 + 10 * n:
                        raise ValueError(f"Invalid map batch at {rel}")
                digest = hashlib.sha256(body).hexdigest()
                if previous and previous["sha256"] != digest:
                    raise ValueError(f"Published content changed in the pinned release: {rel}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(body)
                tmp.replace(dest)
                return {"path": rel, "bytes": len(body), "sha256": digest,
                        "etag": response.headers.get("ETag")}
        except requests.RequestException as exc:
            if attempt == 4 or (exc.response is not None and
                                 exc.response.status_code not in (408, 425, 429, 500, 502, 503, 504)):
                raise
            retry = exc.response.headers.get("Retry-After", "") if exc.response is not None else ""
            time.sleep(max(2 ** attempt, int(retry) if retry.isdecimal() else 0))


CORE = [ATLAS + name for name in ("index.json", "map/meta.json", "map/regions.json",
                                   "map/deep-public-v1.bin", "map/overview.bin")]


def download(workers):
    manifest_path = DATA / "manifest.json"
    prior = read_json(manifest_path) if manifest_path.exists() else {}
    pinned = {r["path"]: r for r in prior.get("files", [])}
    known = {}
    if LEDGER.exists():
        with LEDGER.open("rb+") as receipt_file:
            while True:
                pos = receipt_file.tell()
                line = receipt_file.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    receipt_file.truncate(pos)  # discard a torn last receipt after interruption
                    break
                r = json.loads(line)
                known[r["path"]] = r
    known.update(pinned)
    start = time.monotonic()
    progress(f"download starting, receipts={len(known)}, workers={workers}")
    with LEDGER.open("a", encoding="utf-8", buffering=1) as ledger:
        def record(row):
            if known.get(row["path"]) != row:
                ledger.write(json.dumps(row) + "\n")
                known[row["path"]] = row

        for rel in CORE:
            record(fetch(rel, known.get(rel)))
        paths = sources()
        if len(set(paths)) != len(paths):
            raise ValueError("Duplicate public resource identity")
        failed = []
        tick = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(fetch, p, known.get(p)): p for p in paths}
            for n, job in enumerate(as_completed(jobs), 1):
                try:
                    record(job.result())
                except Exception as exc:
                    failed.append((jobs[job], str(exc)))
                    if len(failed) <= 5:
                        progress(f"failure {failed[-1]}")
                elapsed = time.monotonic() - start
                if n == 1 or n == len(jobs) or elapsed - tick >= 45:
                    progress(f"download {n}/{len(jobs)} elapsed={elapsed:.0f}s "
                             f"eta={elapsed * (len(jobs) - n) / n:.0f}s failures={len(failed)}")
                    check_write(DATA, 10 * GIB, operation="Goodfire download")
                    tick = elapsed
        if failed:
            atomic_json(REPORTS / "failed.json", failed)
            raise RuntimeError(f"{len(failed)} downloads failed. Rerun download to resume.")
    ordered = [known[p] for p in CORE + paths]
    if prior.get("files") != ordered:
        atomic_json(manifest_path, {
            "schema": "goodfire_atlas_local_snapshot.v1", "source_page": PAGE,
            "source_base": BASE, "explorer": EXPLORER, "model": "Qwen3.6-35B-A3B",
            "release": VERSION, "retrieved_utc": stamp(), "file_count": len(ordered),
            "source_bytes": sum(r["bytes"] for r in ordered), "files": ordered,
        })
    (REPORTS / "failed.json").unlink(missing_ok=True)
    # The atomically installed manifest now contains every per-file receipt.
    LEDGER.unlink(missing_ok=True)


def query(args):
    database = DATA / "atlas.sqlite"
    if not database.is_file():
        raise SystemExit("Missing local atlas.sqlite. Run download and build first.")
    if args.id:
        address = re.fullmatch(r"L(\d+)_E(\d+)_N(\d+)__(pos|neg)", args.id)
        if not address:
            raise SystemExit("Expected an ID such as L4_E1_N177__neg")
        l, e, n = map(int, address.groups()[:3])
        if not (l < 40 and e < 256 and n < 512):
            raise SystemExit("ID is outside the 40-layer, 256-expert, 512-neuron release")
        where = "p.pid = ?"
        params = [(l << 18) | (e << 10) | (n << 1) | int(address[4] == "neg")]
    else:
        if not args.text.strip():
            raise SystemExit("Enter a label substring to search")
        where = "instr(lower(p.label), lower(?)) > 0"
        params = [args.text]
    if args.layer is not None:
        where += " AND p.pid >= ? AND p.pid < ?"
        params.extend((args.layer << 18, (args.layer + 1) << 18))
    sql = f"""
        SELECT p.pid, p.layer, p.expert, p.neuron, p.pole, p.label, p.tags,
               p.xq, p.yq, p.fine_region, r.name AS region_name,
               e.source_file AS expert_file, d.source_file AS investigation_file
        FROM poles p
        JOIN experts e ON e.layer=p.layer AND e.expert=p.expert
        LEFT JOIN regions r ON r.level='fine' AND r.id=p.fine_region
        LEFT JOIN investigations d ON d.pid=p.pid
        WHERE {where} ORDER BY p.pid LIMIT ?
    """
    from contextlib import closing
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(sql, (*params, args.limit)):
            record = dict(row)
            record["id"] = detail_id(row["pid"])
            record["tags"] = json.loads(row["tags"])
            print(json.dumps(record, ensure_ascii=False))


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fetch_cmd = actions.add_parser("download", help="resume the pinned public snapshot")
    fetch_cmd.add_argument("--workers", type=int, choices=range(1, 17), default=12, metavar="1..16")
    actions.add_parser("build", help="verify source bytes and build the SQLite index offline")
    lookup = actions.add_parser("query", help="print matching local poles as JSON lines")
    selector = lookup.add_mutually_exclusive_group(required=True)
    selector.add_argument("--id", help="for example L4_E1_N177__neg")
    selector.add_argument("--text", help="literal label substring, case-insensitive for ASCII")
    lookup.add_argument("--layer", type=int, choices=range(40), metavar="0..39")
    lookup.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.action == "query":
        if args.limit < 1:
            parser.error("--limit must be positive")
        query(args)
        return
    checked_dir(DATA, 32 * GIB, operation="Goodfire snapshot")
    checked_dir(REPORTS, 16 * 1024**2, operation="Goodfire import log")
    # An OS-held lock releases automatically after interrupted downloads/builds.
    with (DATA / ".import.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "download":
            download(args.workers)
        else:
            from goodfire_atlas_index import build
            build()


if __name__ == "__main__":
    main()
