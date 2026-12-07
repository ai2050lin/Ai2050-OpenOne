"""Build the queryable index of the local Goodfire release. No network access."""
from collections import Counter
from contextlib import closing
import hashlib
import json
import sqlite3
import struct
import time

import numpy as np

from import_goodfire_atlas import (
    ATLAS, CORE, DATA, RAW, REPORTS, SEARCH, atomic_json, detail_id, progress,
    public_details, read_json, sources, stamp,
)
from deploy.storage_policy import GIB, check_write


def batch(body):
    n, = struct.unpack_from("<I", body)
    if len(body) != 4 + 10 * n:
        raise ValueError("Invalid point buffer")
    x = np.frombuffer(body, dtype="<u2", offset=4, count=n)
    y = np.frombuffer(body, dtype="<u2", offset=4 + 2 * n, count=n)
    pid = np.frombuffer(body, dtype="<u4", offset=4 + 4 * n, count=n)
    region = np.frombuffer(body, dtype="<u2", offset=4 + 8 * n, count=n)
    return pid, x, y, region


SCHEMA = """
CREATE TABLE poles (
    pid INTEGER PRIMARY KEY,
    layer INTEGER GENERATED ALWAYS AS (pid >> 18) VIRTUAL,
    expert INTEGER GENERATED ALWAYS AS ((pid >> 10) & 255) VIRTUAL,
    neuron INTEGER GENERATED ALWAYS AS ((pid >> 1) & 511) VIRTUAL,
    pole TEXT GENERATED ALWAYS AS (CASE (pid & 1) WHEN 0 THEN 'pos' ELSE 'neg' END) VIRTUAL,
    label TEXT, tags TEXT NOT NULL, xq INTEGER, yq INTEGER, fine_region INTEGER
);
CREATE TABLE regions (
    level TEXT, id INTEGER, parent INTEGER, name TEXT, blurb TEXT,
    n INTEGER, x REAL, y REAL, PRIMARY KEY (level,id)
) WITHOUT ROWID;
CREATE TABLE experts (
    layer INTEGER, expert INTEGER, family INTEGER, label TEXT, summary TEXT,
    source_file TEXT, PRIMARY KEY (layer,expert)
) WITHOUT ROWID;
CREATE TABLE families (id INTEGER PRIMARY KEY, name TEXT, blurb TEXT, n INTEGER);
CREATE TABLE investigations (
    pid INTEGER PRIMARY KEY, atlas_label TEXT, source_file TEXT,
    overlay_xq INTEGER, overlay_yq INTEGER, overlay_fine_region INTEGER
);
CREATE TABLE metadata (key TEXT PRIMARY KEY, json_value TEXT) WITHOUT ROWID;
"""


def build():
    start = time.monotonic()
    manifest = read_json(DATA / "manifest.json")
    files = {a["path"]: a for a in manifest["files"]}
    if len(files) != manifest["file_count"] or set(files) != set(CORE + sources()):
        raise ValueError("Manifest does not cover exactly the release indices")
    checked = set()

    def content(rel):
        body = (RAW / rel).read_bytes()
        info = files[rel]
        if len(body) != info["bytes"] or hashlib.sha256(body).hexdigest() != info["sha256"]:
            raise ValueError(f"Snapshot hash/size mismatch: {rel}")
        checked.add(rel)
        return body

    idx = json.loads(content(ATLAS + "index.json"))
    meta = json.loads(content(ATLAS + "map/meta.json"))
    regions = json.loads(content(ATLAS + "map/regions.json"))
    terms = 0
    for rel in SEARCH:
        buf = content(rel)
        size, = struct.unpack_from("<I", buf)
        entries = json.loads(buf[4:4 + size])
        for entry in entries.values():
            df, offset = entry[:2]
            if df < 1 or (offset >= 0 and (len(entry) != 3 or entry[2] < 1
                                          or offset + entry[2] > len(buf) - 4 - size)):
                raise ValueError(f"Invalid search postings offset in {rel}")
        terms += len(entries)
    if idx["layers"] != 40 or len(idx["grid"]) != 40 or any(len(r) != 256 for r in idx["grid"]):
        raise ValueError("Unexpected architecture for this release")
    slots = idx["layers"] * 256 * 512 * 2
    xq = np.zeros(slots, dtype=np.uint16)
    yq = np.zeros_like(xq)
    fine = np.full(slots, -1, dtype=np.int32)
    progress(f"build map 0/{len(meta['cells'])}")
    for key, expected in meta["cells"].items():
        pid, x, y, reg = batch(content(ATLAS + f"map/cells/c{key}.bin"))
        if (len(pid) != expected or np.any(pid >= slots) or len(np.unique(pid)) != expected
                or np.any(fine[pid] != -1)):
            raise ValueError(f"Incorrect count, duplicate or out-of-range pole in {key}")
        xq[pid], yq[pid], fine[pid] = x, y, reg
    n_mapped = int(np.count_nonzero(fine >= 0))
    if n_mapped != meta["n"] or not set(np.unique(fine)) <= {-1, *(r["id"] for r in regions["fine"])}:
        raise ValueError("Invalid global map coverage or unknown region")
    subsets = {}
    overlay = {}
    overlay_differences = []
    for kind in ("overview", "deep-public-v1"):
        pid, x, y, reg = batch(content(ATLAS + f"map/{kind}.bin"))
        if len(np.unique(pid)) != len(pid) or np.any(pid >= slots) or np.any(fine[pid] < 0):
            raise ValueError(f"{kind} includes duplicate or unknown identities")
        different = (x != xq[pid]) | (y != yq[pid]) | (reg != fine[pid])
        if kind == "overview" and different.any():
            raise ValueError("Overview disagrees with detailed cells")
        if kind == "deep-public-v1":
            overlay = {int(p): (int(u), int(v), int(r)) for p, u, v, r in zip(pid, x, y, reg)}
            for p in pid[different]:
                overlay_differences.append({"pid": int(p), "overlay": overlay[int(p)],
                                            "cell": [int(xq[p]), int(yq[p]), int(fine[p])]})
        subsets[kind] = len(pid)
    if subsets["overview"] != meta["overview"]["n"]:
        raise ValueError("Overview count mismatch")
    tmp = DATA / "atlas.sqlite.building"
    check_write(tmp, 12 * GIB, operation="Goodfire SQLite")
    # A failed build may be restarted. Only the successfully verified file is published.
    tmp.unlink(missing_ok=True)
    tag_cache = {}
    counts = Counter()
    with closing(sqlite3.connect(tmp)) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO families VALUES (?,?,?,?)",
                       [(r["id"], r["name"], r["blurb"], r["n"]) for r in idx["families"]])
        for level, records in regions.items():
            db.executemany("INSERT INTO regions VALUES (?,?,?,?,?,?,?,?)",
                           ((level, r["id"], r.get("parent"), r.get("name"), r.get("blurb"),
                             r["n"], r["x"], r["y"]) for r in records))
        for key, value in {"model": manifest["model"], "source": manifest["source_page"],
                           "release": manifest["release"], "map_bounds": meta["bounds"]}.items():
            db.execute("INSERT INTO metadata VALUES (?,?)", (key, json.dumps(value)))
        for l, grid in enumerate(idx["grid"]):
            for e, entry in enumerate(grid):
                rel = ATLAS + f"experts/L{l}_E{e}.json"
                shard = json.loads(content(rel))
                if (shard["L"], shard["E"], shard["family"], shard["expert_label"]) != (l, e, entry[0], entry[1]):
                    raise ValueError(f"Expert identity mismatch: {rel}")
                db.execute("INSERT INTO experts VALUES (?,?,?,?,?,?)",
                           (l, e, shard["family"], shard["expert_label"], shard["summary"], rel))
                if sorted(row[0] for row in shard["neurons"]) != list(range(512)):
                    raise ValueError(f"Missing or repeated neuron: {rel}")
                values = []
                for neuron, pl, pt, nl, nt, _deep in shard["neurons"]:
                    for sign, (label, tags) in enumerate(((pl, pt), (nl, nt))):
                        pole_id = (l << 18) | (e << 10) | (neuron << 1) | sign
                        reg = int(fine[pole_id])
                        key = tuple(tags)
                        if key not in tag_cache:
                            tag_cache[key] = json.dumps(tags, separators=(",", ":"))
                        mapped = reg >= 0
                        counts[("mapped" if mapped else "unmapped",
                                "text" if (label or "").strip() else "empty")] += 1
                        values.append((pole_id, label, tag_cache[key],
                                       int(xq[pole_id]) if mapped else None,
                                       int(yq[pole_id]) if mapped else None, reg if mapped else None))
                db.executemany("INSERT INTO poles(pid,label,tags,xq,yq,fine_region) VALUES (?,?,?,?,?,?)", values)
            db.commit()
            elapsed = time.monotonic() - start
            progress(f"build layers {l + 1}/40 elapsed={elapsed:.0f}s eta={elapsed*(39-l)/(l+1):.0f}s")
            check_write(tmp, GIB, operation="Goodfire SQLite")
        for pid in public_details():
            name = detail_id(pid)
            rel = f"ns11_pages/data/{name}.json"
            d = json.loads(content(rel))
            if d["pid"] != name or (d["layer"], d["expert"], d["neuron"]) != (pid >> 18, (pid >> 10) & 255, (pid >> 1) & 511):
                raise ValueError(f"Investigation identity mismatch: {rel}")
            db.execute("INSERT INTO investigations VALUES (?,?,?,?,?,?)",
                       (pid, d.get("atlas_label"), rel, *overlay[pid]))
        db.commit()
        if checked != set(files) or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Database verification failed")
        actual = db.execute("SELECT count(*),count(xq),count(yq),count(fine_region) FROM poles").fetchone()
        if actual != (slots, n_mapped, n_mapped, n_mapped):
            raise ValueError(f"Inconsistent SQLite coverage: {actual}")
    tmp.replace(DATA / "atlas.sqlite")
    report = {
        "verified_utc": stamp(), "release": manifest["release"], "source_files_checked": len(checked),
        "source_bytes": manifest["source_bytes"], "sqlite_bytes": (DATA / "atlas.sqlite").stat().st_size,
        "manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
        "layers": len(idx["grid"]), "experts": sum(map(len, idx["grid"])), "neurons": slots // 2,
        "pole_slots": slots, "map_points": n_mapped, "overview_points": subsets["overview"],
        "public_detail_poles": subsets["deep-public-v1"], "families": len(idx["families"]),
        "map_cells": len(meta["cells"]), "search_buckets": len(SEARCH), "search_terms": terms,
        "regions": {k: len(v) for k, v in regions.items()},
        "coverage": {f"{a}_{b}": counts[a, b] for a in ("mapped", "unmapped") for b in ("text", "empty")},
        "sqlite_quick_check": "ok", "overlay_cell_differences": overlay_differences,
    }
    atomic_json(REPORTS / "verification.json", report)
    progress(f"build verified {actual[0]} pole slots, {actual[1]} mapped, {len(checked)} source files")
