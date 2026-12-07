"""Build, verify or install the pinned Goodfire 35B public atlas."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tarfile
import time

from deploy.storage_policy import GIB, check_write, staging_file

RELEASE = "2026-11-09-082204"
MODEL = "Qwen3.6-35B-A3B"
MANIFEST_SHA = "255dbbc6cb029b68e1510af24e589daba66dc201e60221cb5942b2971db723bc"
DB_SHA = "1f397ed03c9399285a67a17f39eea3fd6e516dd86e28474f55ad3a7fe19043ee"
DB_BYTES = 5956583424
SCHEMA = "goodfire_35b_transport.v1"
BLOCK = 8 * 2**20
PUBLIC_PATH = re.compile(
    r"(label_atlas_data/(index\.json|map/(meta\.json|regions\.json|overview\.bin|deep-public-v1\.bin|cells/c\d+_\d+\.bin)"
    r"|search/b\d+\.bin|experts/L\d+_E\d+\.json)|ns11_pages/data/L\d+_E\d+_N\d+__(pos|neg)\.json)"
)


def require(value, message):
    if not value:
        raise ValueError(message)


def as_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def public_files(source, kind):
    require(hashlib.sha256(source).hexdigest() == MANIFEST_SHA, "Wrong original release manifest")
    original = json.loads(source)
    require((original["model"], original["release"]) == (MODEL, RELEASE), "Wrong Goodfire snapshot")
    entries = {}
    for row in original["files"]:
        rel, size, digest = row["path"], row["bytes"], row["sha256"]
        require(PUBLIC_PATH.fullmatch(rel) and type(size) is int and size > 0 and re.fullmatch("[0-9a-f]{64}", digest),
                f"Invalid source path or identity: {rel}")
        source_only = rel == "label_atlas_data/index.json" or rel.startswith("label_atlas_data/experts/")
        if source_only == (kind == "source"):
            entries["raw/" + rel] = (size, digest)
    if kind == "runtime":
        entries["atlas.sqlite"] = (DB_BYTES, DB_SHA)
    return entries


class Progress:
    def __init__(self, step, total):
        self.step = step
        self.total = total
        self.done = 0
        self.started = self.last = time.monotonic()

    def update(self, size):
        self.done += size
        now = time.monotonic()
        if self.done == size or now - self.last >= 25 or self.done == self.total:
            elapsed = now - self.started
            eta = elapsed * (self.total - self.done) / max(self.done, 1)
            print(f"{self.step}: {self.done/GIB:.2f}/{self.total/GIB:.2f} GiB; elapsed {elapsed:.0f}s; ETA {eta:.0f}s",
                  flush=True)
            self.last = now


class HashedReader:
    def __init__(self, stream, progress):
        self.stream = stream
        self.progress = progress
        self.digest = hashlib.sha256()

    def read(self, size):
        content = self.stream.read(size)
        self.digest.update(content)
        self.progress.update(len(content))
        return content


def add(tar, name, size, stream):
    entry = tarfile.TarInfo(name)
    entry.size = size
    entry.mode = 0o644
    tar.addfile(entry, stream)


def build(source, target, kind):
    source = source.resolve(strict=True)
    manifest = (source / "manifest.json").read_bytes()
    entries = public_files(manifest, kind)
    size = sum(n for n, _ in entries.values())
    target = check_write(target, size + 32 * 2**20, operation="打包 Goodfire 35B 图谱")
    require(not target.exists(), f"Pack already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    header = as_json({"schema": SCHEMA, "release": RELEASE, "model": MODEL, "kind": kind,
                      "bytes": size, "files": len(entries)})
    progress = Progress("pack " + kind, size)
    with staging_file(target) as partial:
        with tarfile.open(partial, "w:gz", compresslevel=1, copybufsize=BLOCK) as stream:
            add(stream, "transport.json", len(header), io.BytesIO(header))
            add(stream, "manifest.json", len(manifest), io.BytesIO(manifest))
            for name, (size, digest) in sorted(entries.items()):
                f = source / name
                require(f.resolve(strict=True).is_relative_to(source) and not f.is_symlink() and f.stat().st_size == size,
                        f"Source file differs: {name}")
                with f.open("rb") as plain:
                    checked = HashedReader(plain, progress)
                    add(stream, name, size, checked)
                    require(checked.digest.hexdigest() == digest, f"Source SHA-256 mismatch: {name}")
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    target.with_name(target.name + ".sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii", newline="\n")
    print(f"packed {target.name} bytes={target.stat().st_size} sha256={digest}", flush=True)


def read_header(stream, name, maximum):
    item = stream.next()
    require(item and item.isfile() and item.name == name and 0 < item.size <= maximum, f"Missing {name}")
    return stream.extractfile(item).read()


def headers(stream):
    kind = json.loads(read_header(stream, "transport.json", 4096))
    require((kind.get("schema"), kind.get("release"), kind.get("model")) == (SCHEMA, RELEASE, MODEL)
            and kind.get("kind") in {"runtime", "source"}, "Unknown Goodfire pack")
    original = read_header(stream, "manifest.json", 8 * 2**20)
    files = public_files(original, kind["kind"])
    require(kind["files"] == len(files) and kind["bytes"] == sum(v[0] for v in files.values()), "Pack coverage differs")
    return kind, original, files


def verify(archive, install_root=None, reserve=4):
    stage = None
    published = False
    try:
        with tarfile.open(archive, "r|gz", bufsize=BLOCK) as stream:
            header, original, files = headers(stream)
            if install_root is not None:
                require(header["kind"] == "runtime", "The separate source-preservation pack is for offline storage")
                target = check_write(install_root.resolve() / RELEASE, header["bytes"] + int(reserve * GIB),
                                     operation="部署 Goodfire 35B 图谱")
                require(not target.exists(), f"Release already exists: {target}")
                pending = target.with_name(target.name + f".staging-{os.getpid()}")
                pending.mkdir(parents=True)
                stage = pending
                (stage / "manifest.json").write_bytes(original)
            todo = dict(files)
            progress = Progress("verify " + header["kind"], header["bytes"])
            while (member := stream.next()) is not None:
                name = member.name
                require(member.isfile() and name in todo, f"Unexpected, non-regular or repeated member: {name}")
                size, digest = todo.pop(name)
                require(member.size == size, f"Member size mismatch: {name}")
                with stream.extractfile(member) as source:
                    reader = HashedReader(source, progress)
                    if stage is None:
                        while reader.read(BLOCK):
                            pass
                    else:
                        destination = stage / name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with destination.open("xb") as target_stream:
                            shutil.copyfileobj(reader, target_stream, BLOCK)
                    require(reader.digest.hexdigest() == digest, f"Member SHA-256 mismatch: {name}")
            require(not todo, "Archive is incomplete")
        if stage is not None:
            with closing(sqlite3.connect((stage / "atlas.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
                require(db.execute("SELECT COUNT(*) FROM investigations").fetchone() == (2930,), "Deep-card index is incomplete")
            stage.rename(target)
            published = True
            print(f"installed {target}", flush=True)
        else:
            print(f"verified {header['files']} files, {header['bytes']} bytes", flush=True)
        return header
    finally:
        if not published and stage is not None and stage.is_dir() and not stage.is_symlink():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_cmd = sub.add_parser("build")
    build_cmd.add_argument("--source", required=True, type=Path)
    build_cmd.add_argument("--out", required=True, type=Path)
    build_cmd.add_argument("--kind", required=True, choices=("runtime", "source"))
    sub.add_parser("verify").add_argument("--archive", required=True, type=Path)
    ins = sub.add_parser("install")
    ins.add_argument("--archive", required=True, type=Path)
    ins.add_argument("--root", required=True, type=Path)
    ins.add_argument("--reserve-gib", type=float, default=4)
    args = parser.parse_args()
    if args.command == "build":
        build(args.source, args.out, args.kind)
    else:
        reserve = getattr(args, "reserve_gib", 4)
        require(reserve >= 0.25, "Supply a reserve of at least 0.25 GiB")
        verify(args.archive, getattr(args, "root", None), reserve)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, tarfile.TarError, sqlite3.Error) as exc:
        raise SystemExit(str(exc)) from None
