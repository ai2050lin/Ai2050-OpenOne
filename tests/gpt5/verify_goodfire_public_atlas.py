"""Offline readback of this external data import, with no model execution."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from import_goodfire_atlas import ATLAS, DATA, RAW, REPORTS, atomic_json


def verify():
    db_path = DATA / "atlas.sqlite"
    verification = json.loads((REPORTS / "verification.json").read_bytes())
    checked = 0
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        # A positive and negative lookup in each layer, compared to raw expert JSON.
        for layer in range(40):
            expert = (19 + 89 * layer) % 256
            neuron = (511 - 67 * layer) % 512
            shard = json.loads((RAW / ATLAS / f"experts/L{layer}_E{expert}.json").read_bytes())
            row, = (r for r in shard["neurons"] if r[0] == neuron)
            for sign in (0, 1):
                pid = 2 * (neuron + 512 * (expert + 256 * layer)) + sign
                found = db.execute("SELECT layer,expert,neuron,pole,label,tags FROM poles WHERE pid=?",
                                   (pid,)).fetchone()
                expected = (layer, expert, neuron, ("pos", "neg")[sign], row[1 + 2 * sign])
                if found is None or found[:5] != expected or json.loads(found[5]) != row[2 + 2 * sign]:
                    raise ValueError(f"Source / SQL pole mismatch at {pid}")
                checked += 1
        # Independent scalar decoding of the first and last point of every source cell.
        cells = sorted((RAW / ATLAS / "map/cells").glob("*.bin"))
        points = 0
        for cell in cells:
            raw = cell.read_bytes()
            n, = struct.unpack_from("<I", raw)
            for i in sorted({0, n - 1}):
                x, = struct.unpack_from("<H", raw, 4 + 2*i)
                y, = struct.unpack_from("<H", raw, 4 + 2*(n+i))
                pid, = struct.unpack_from("<I", raw, 4 + 4*(n+i))
                region, = struct.unpack_from("<H", raw, 4 + 8*n + 2*i)
                observed = db.execute("SELECT xq,yq,fine_region FROM poles WHERE pid=?", (pid,)).fetchone()
                if observed != (x,y,region):
                    raise ValueError(f"Source / SQL map mismatch in {cell.name} at {i}")
                points += 1
        checks = {
            "experts": db.execute("SELECT count(*) FROM experts").fetchone()[0],
            "public_detail_poles": db.execute("SELECT count(*) FROM investigations").fetchone()[0],
            "families": db.execute("SELECT count(*) FROM families").fetchone()[0],
            "map_cells": len(cells),
        }
        if any(verification[k] != v for k,v in checks.items()):
            raise ValueError("Auxiliary counts disagree with snapshot")
        summaries = dict(db.execute("SELECT level,count(*) FROM regions GROUP BY level"))
        if summaries != verification["regions"]:
            raise ValueError("Region hierarchy is incomplete")
        region_orphans = db.execute("""
            SELECT count(*) FROM regions child LEFT JOIN regions parent
              ON parent.level=CASE child.level WHEN 'fine' THEN 'mid' WHEN 'mid' THEN 'top' END
              AND parent.id=child.parent
            WHERE child.level IN ('fine','mid') AND parent.id IS NULL
        """).fetchone()[0]
        if region_orphans:
            raise ValueError(f"{region_orphans} regions have missing parents")

    def query(*args):
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / "tools/import_goodfire_atlas.py"),
                                 "query", *args], capture_output=True, check=True, encoding="utf-8")
        return [json.loads(s) for s in result.stdout.splitlines()]

    row, = query("--id", "L4_E1_N177__neg")
    card = json.loads((RAW / row["investigation_file"]).read_bytes())
    if row["id"] != card["pid"] or row["pole"] != "neg":
        raise ValueError("CLI pole / investigation mismatch")
    keyword, = query("--text", "color", "--layer", "4", "--limit", "1")
    if "color" not in keyword["label"].lower() or keyword["layer"] != 4:
        raise ValueError("CLI keyword filter mismatch")
    with db_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sqlite_sha256": digest, "pole_readbacks": checked, "cell_point_readbacks": points,
            "cells_checked": len(cells), "region_orphans": region_orphans,
            "cli_id_readback": row["id"], "cli_keyword_readback": keyword["id"], "status": "passed"}


if __name__ == "__main__":
    report = verify()
    atomic_json(REPORTS / "readback.json", report)
    print(json.dumps(report, indent=2))
