"""Package a built web client and its versioned replay as a Python zipapp."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.install_cross_layer_workbench import RESOURCE, digest, read_bundle
from deploy.storage_policy import pack_target, staging_file


def pack(dist, output):
    source = ROOT/"deploy/workspace_data"
    catalog = json.loads((source/"catalog.json").read_bytes())
    entry = next(row for row in catalog["resources"] if row["id"] == RESOURCE)
    files = {
        "resource.json": (source/entry["file"]).read_bytes(),
        "resource-entry.json": json.dumps(entry).encode(),
        **{f"web/{name}":(dist/name).read_bytes() for name in ("index.html", "annotation.html")},
    }
    for asset in sorted((dist/"assets").iterdir()):
        if not asset.is_file() or asset.is_symlink():
            raise ValueError(f"Unexpected built asset {asset}")
        files[f"web/assets/{asset.name}"] = asset.read_bytes()
    installer = (ROOT/"deploy/install_cross_layer_workbench.py").read_bytes()
    manifest = {"schema": "ai2050-workbench-update.v1", "files": {name:digest(data) for name,data in files.items()}}
    target = pack_target(output, sum(map(len, files.values()))+len(installer), len(files)+2)
    with staging_file(target) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name,data in {**files, "manifest.json":json.dumps(manifest), "__main__.py":installer}.items():
                archive.writestr(name, data)
        read_bundle(temporary)
    checksum = target.with_suffix(target.suffix+".sha256")
    with staging_file(checksum) as temporary:
        temporary.write_bytes(f"{digest(target.read_bytes())}  {target.name}\n".encode("ascii"))
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dist", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.dist, args.output)
