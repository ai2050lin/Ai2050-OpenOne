"""Retire old centre tests with a workstation backup or explicit in-place discard."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy import center_data_rebuild as rebuild
from deploy.storage_policy import GIB, check_write, staging_file

SCHEMA = "ai2050_center_cold_stream.v1"
PROOF_SCHEMA = "ai2050_center_cold_receipt.v1"
CHUNK = 8 * 2**20
EMPTY_SHA = hashlib.sha256(b"").hexdigest()
OBJECT_PATH = re.compile(r"(research_library/test_archive/objects/[a-f0-9]{64}|objects/[a-f0-9]{2}/[a-f0-9]{64})")


def require(ok, message):
    rebuild.require(ok, message)


def backup_manifest(paths, job, plan_sha):
    rows = []
    for rel in rebuild.COMPONENTS[:2]:
        f = paths / rel
        require(f.is_file() and not f.is_symlink(), f"Missing rollback database {rel}")
        rows.append({"name": rel.as_posix(), "bytes": f.stat().st_size, "sha256": rebuild.file_hash(f)})
    for rel in rebuild.COMPONENTS[2:]:
        for name, size in rebuild.check_object_store(paths, rel).items():
            file = rel / name
            rows.append({"name": file.as_posix(), "bytes": size, "sha256": file.name})
    return {"schema": SCHEMA, "job": job, "plan_sha256": plan_sha, "files": rows}


def validate_manifest(manifest, job, plan_sha):
    require((manifest.get("schema"), manifest.get("job"), manifest.get("plan_sha256")) == (SCHEMA, job, plan_sha),
            "Backup belongs to a different cleanup plan")
    private = rebuild.PRIVATE_DB.as_posix()
    dist = rebuild.DIST_DB.as_posix()
    seen = set()
    for row in manifest["files"]:
        name, size, value = row["name"], row["bytes"], row["sha256"]
        require(isinstance(name, str) and name not in seen, f"Invalid or duplicate cold manifest member: {name!r}")
        require(type(size) is int and size >= 0, f"Invalid cold manifest size for {name}: {size!r}")
        require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"Invalid cold manifest SHA-256: {name}")
        seen.add(name)
        if name in (private, dist):
            require(size > 0, f"Empty rollback database: {name}")
        else:
            require(OBJECT_PATH.fullmatch(name) and Path(name).name == value, f"Unexpected backup member {name}")
            require((size == 0) == (value == EMPTY_SHA), f"Cold manifest empty-content hash differs: {name}")
    require({private, dist} <= seen, "Backup is missing a database")


def write_stream(old, manifest, target):
    with tarfile.open(fileobj=target, mode="w|", bufsize=CHUNK, copybufsize=CHUNK) as output:
        raw = rebuild.encode(manifest)
        head = tarfile.TarInfo("backup-manifest.json")
        head.size = len(raw)
        head.mode = 0o600
        output.addfile(head, io.BytesIO(raw))
        for record in manifest["files"]:
            path = old / record["name"]
            require(not path.is_symlink() and path.is_file() and path.stat().st_size == record["bytes"],
                    f"Rollback file changed: {record['name']}")
            member = tarfile.TarInfo(record["name"])
            member.size = record["bytes"]
            member.mode = 0o600
            with path.open("rb") as handle:
                output.addfile(member, handle)


def header(stream, job, plan_sha):
    item = stream.next()
    require(item and item.isfile() and item.name == "backup-manifest.json" and 0 < item.size <= 32 * 2**20,
            "Missing cold backup header. SSH stdout must contain only the backup stream.")
    raw = stream.extractfile(item).read()
    manifest = json.loads(raw)
    validate_manifest(manifest, job, plan_sha)
    return manifest, hashlib.sha256(raw).hexdigest()


def verify_local(path, job, plan_sha):
    with tarfile.open(path, "r|", bufsize=CHUNK) as src:
        manifest, identity = header(src, job, plan_sha)
        expected = {r["name"]: r for r in manifest["files"]}
        total = count = size = 0
        began = since = time.monotonic()
        while (member := src.next()) is not None:
            row = expected.pop(member.name, None)
            require(row and member.isfile() and member.size == row["bytes"], f"Bad member {member.name}")
            digest = hashlib.sha256()
            with src.extractfile(member) as stream:
                while block := stream.read(CHUNK):
                    digest.update(block)
                    size += len(block)
                    now = time.monotonic()
                    if now - since >= 30:
                        total = total or sum(r["bytes"] for r in manifest["files"])
                        elapsed = now - began
                        print(f"backup readback {size/GIB:.2f}/{total/GIB:.2f} GiB; "
                              f"elapsed {elapsed:.0f}s; ETA {elapsed*(total-size)/size:.0f}s", flush=True)
                        since = now
            require(digest.hexdigest() == row["sha256"], f"Corrupt backup member {member.name}")
            count += 1
        require(not expected, "Missing backup members")
    return {"schema": PROOF_SCHEMA, "job": job, "plan_sha256": plan_sha, "manifest_sha256": identity,
            "payload_bytes": size, "files": count, "tar_bytes": path.stat().st_size,
            "tar_sha256": rebuild.file_hash(path), "verified_utc": datetime.now(timezone.utc).isoformat()}


def fetch(args):
    require(re.fullmatch(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+", args.ssh), "Use user@host")
    require(args.remote_app.startswith("/") and args.data_dir.startswith("/"), "Server paths must be absolute")
    command = shlex.join(["sudo", "-n", args.remote_python, str(Path(args.remote_app).as_posix()) +
                         "/deploy/center_single_disk_cleanup.py", "stream", "--data-dir", args.data_dir,
                         "--job", args.job, "--plan-sha", args.plan_sha])
    out = check_write(args.out, operation="保存服务器冷备份")
    require(not out.exists(), f"Backup already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["ssh", "-T", args.ssh, command], stdout=subprocess.PIPE) as ssh:
        try:
            with staging_file(out) as temp:
                # Preserve the received tar bytes unchanged on Windows.
                began = last = time.monotonic()
                read_count = 0
                with temp.open("wb") as destination:
                    total = 0
                    while data := ssh.stdout.read(CHUNK):
                        destination.write(data)
                        read_count += len(data)
                        if not total:
                            with temp.open("rb") as staging:
                                destination.flush()
                                with tarfile.open(fileobj=staging, mode="r|", bufsize=512) as probe:
                                    manifest, _ = header(probe, args.job, args.plan_sha)
                            total = sum(r["bytes"] for r in manifest["files"])
                            check_write(out, max(0, total - read_count) + 16 * 2**20, operation="冷备份剩余空间")
                        now = time.monotonic()
                        if now - last >= 30:
                            elapsed = now - began
                            print(f"SSH backup {read_count/GIB:.2f}/{total/GIB:.2f} GiB; elapsed {elapsed:.0f}s; "
                                  f"ETA {max(0,elapsed*(total-read_count)/read_count):.0f}s", flush=True)
                            last = now
                require(ssh.wait() == 0, "Backup stream failed")
                proof = verify_local(temp, args.job, args.plan_sha)
        except BaseException:
            if ssh.poll() is None:
                ssh.kill()
            raise
    path = out.with_name(out.name + ".proof.json")
    rebuild.write(path, proof)
    print(f"Verified backup: {out}\nUpload only this proof to the server: {path}", flush=True)


def apply(args, root, work, old, plan):
    stage = work / "stage"
    require(not stage.exists() and not old.exists(), "A cutover attempt already exists for this job")
    require(shutil.disk_usage(root).free >= 512 * 2**20, "Leave 512 MiB for staged SQLite files")
    app = rebuild.runtime(args.service, root)
    rebuild.systemctl("stop", args.service)
    switched = False
    try:
        require(int(rebuild.systemctl("show", args.service, "--property=MainPID", "--value")) == 0, "Centre did not stop")
        require(rebuild.make_plan(root, rebuild.read(args.keep), rebuild.protected_text(app, root)) == plan
                and not plan["active_tasks"], "Inventory changed or leases remain. Generate a fresh plan.")
        for rel in rebuild.COMPONENTS[:2]:
            rebuild.checkpoint(root, rel)
        stage.mkdir()
        rebuild.prepare_stage(root, stage, plan)
        rebuild.swap_into_place(root, stage, old)
        switched = True
        manifest = backup_manifest(old, args.job, args.plan_sha)
        rebuild.write(work / "backup-manifest.json", manifest)
        state = rebuild.write_state(root)
        rebuild.systemctl("start", args.service)
        rebuild.health(args.health)
        rebuild.verify_live(root, plan)
        rebuild.write(work / "ready.json", {"write_state": state})
    except BaseException:
        if switched:
            rebuild.systemctl("stop", args.service)
            for rel in rebuild.COMPONENTS[:2]:
                rebuild.checkpoint(root, rel)
            rebuild.swap_into_place(root, old, work / "failed")
        rebuild.systemctl("start", args.service)
        raise
    print("Cutover passed. The old files still exist. Reclaim requires a verified backup or explicit in-place discard.",
          flush=True)


def verify_retained_payload(root, plan, manifest):
    for rel in rebuild.COMPONENTS[:2]:
        with closing(rebuild.sql_read(root / rel)) as db:
            require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)] and
                    db.execute("PRAGMA foreign_key_check").fetchone() is None, f"Live database failed its check: {rel}")
    sizes = {row["name"]: row["bytes"] for row in manifest["files"]}
    started = last = time.monotonic()
    total = sum(len(files) for files in plan["retained_paths"].values())
    done = 0
    for base, filenames in plan["retained_paths"].items():
        for name in filenames:
            relative = Path(base) / name
            path = root / relative
            require(path.resolve(strict=True) == path and path.is_file()
                    and path.stat().st_size == sizes.get(relative.as_posix()) and rebuild.file_hash(path) == path.name,
                    f"Retained object differs from the quarantined inventory: {relative}")
            done += 1
            now = time.monotonic()
            if done == 1 or done == total or now - last >= 30:
                elapsed = now - started
                print(f"Retained objects {done}/{total}, elapsed {elapsed:.0f}s, "
                      f"remaining ~{elapsed * (total - done) / done:.0f}s", flush=True)
                last = now


def reclaim(args, root, work, old, plan, manifest):
    require(args.confirm == args.job, "Pass --confirm with the exact job ID")
    require(bool(args.proof) != args.discard_old, "Select either a verified backup or explicit in-place discard")
    identity = hashlib.sha256(rebuild.encode(manifest)).hexdigest()
    proof = rebuild.read(args.proof) if args.proof else None
    if args.discard_old:
        policy = rebuild.read(args.keep)
        require(set(policy["private_runs"]) <= set(plan["keep_private_runs"]),
                "Reviewed plan omits a current protected run. Roll back and regenerate the plan.")
        rebuild.runtime(args.service, root)
    else:
        expected = (PROOF_SCHEMA, args.job, args.plan_sha, identity, len(manifest["files"]),
                    sum(r["bytes"] for r in manifest["files"]))
        actual = tuple(proof.get(k) for k in ("schema", "job", "plan_sha256", "manifest_sha256", "files", "payload_bytes"))
        require(actual == expected and re.fullmatch(r"[a-f0-9]{64}", proof.get("tar_sha256", "")),
                "Workstation proof does not match the retired snapshot")
    record = {"mode": "discard_without_backup" if args.discard_old else "verified_backup", "job": args.job,
              "plan_sha256": args.plan_sha, "manifest_sha256": identity, "archive_proof": proof}
    receipt = work / "reclaimed.json"
    started = work / "reclaim-started.json"
    if receipt.is_file():
        previous = rebuild.read(receipt)
        require(all(previous.get(k) == v for k, v in record.items()) and not old.exists(),
                "This job has a different reclaim receipt")
        print("Reclaim already completed", flush=True)
        return
    if started.is_file():
        previous = rebuild.read(started)
        require(all(previous.get(k) == v for k, v in record.items()), "Retry reclaim with the original mode and plan")
        before = previous["free_before_bytes"]
    else:
        require(old.is_dir(), "Quarantined data is missing before reclaim")
        before = shutil.disk_usage(root).free
    rebuild.health(args.health)
    rebuild.verify_live(root, plan)
    if args.discard_old:
        verify_retained_payload(root, plan, manifest)
    files = {r["name"]: r for r in manifest["files"]}
    index = {}
    for rel in rebuild.COMPONENTS[2:]:
        prefix = rel.as_posix() + "/"
        index[str(rel)] = {name[len(prefix):]: row["bytes"] for name, row in files.items() if name.startswith(prefix)}
    for rel in rebuild.COMPONENTS[:2]:
        path = old / rel
        if path.exists() or (args.discard_old and not started.is_file()):
            require(path.resolve(strict=True) == path and path.is_file() and rebuild.file_hash(path) == files[rel.as_posix()]["sha256"],
                    "The database changed since quarantine")
    if not started.is_file():
        if args.discard_old:
            for rel in rebuild.COMPONENTS[2:]:
                require(rebuild.check_object_store(old, rel) == index[str(rel)], "Quarantined object inventory changed")
        check_write(started, 64 * 1024, operation="记录中心数据回收")
        rebuild.write(started, {**record, "free_before_bytes": before, "started_utc": datetime.now(timezone.utc).isoformat()})
    if old.exists():
        rebuild.release_rollback_copy(old, index)
    free = shutil.disk_usage(root).free
    rebuild.write(receipt, {**record, "free_delta_bytes": free - before, "free_after_bytes": free,
                            "finished_utc": datetime.now(timezone.utc).isoformat()})
    print(f"Space now available: {rebuild.pretty(free)}", flush=True)


def server(args):
    root = args.data_dir.resolve(strict=True)
    base = root / ".single-disk-rebuild"
    work = base / args.job
    require(base.resolve() == base and work.resolve() == work, "Work directory escapes the centre directory")
    old = work / "old"
    if args.action == "plan":
        app = rebuild.runtime(args.service, root)
        require(all((root / p).resolve(strict=True) == root / p and (root / p).stat().st_dev == root.stat().st_dev
                    for p in rebuild.COMPONENTS), "The four active components must use the same data filesystem")
        plan = rebuild.make_plan(root, rebuild.read(args.keep), rebuild.protected_text(app, root))
        check_write(work, 8 * 2**20, operation="旧实验清理预览")
        work.mkdir(parents=True, mode=0o700)
        rebuild.write(work / "plan.json", plan)
        print(f"plan: {work/'plan.json'}\nplan SHA: {rebuild.file_hash(work/'plan.json')}")
        print(f"Retired payload upper bound: {rebuild.pretty(plan['retire_nominal_bytes'])}; active leases: {len(plan['active_tasks'])}")
        return
    require(args.plan_sha == rebuild.file_hash(work / "plan.json"), "Use the SHA of the exact plan you reviewed")
    plan = rebuild.read(work / "plan.json")
    require(plan["root"] == str(root), "This plan belongs to a different data directory")
    with rebuild.lock_job(root):
        if args.action == "apply":
            apply(args, root, work, old, plan)
            return
        require((work / "ready.json").is_file() and old.resolve() == old, "Cutover is incomplete or unsafe")
        manifest = rebuild.read(work / "backup-manifest.json")
        validate_manifest(manifest, args.job, args.plan_sha)
        if args.action == "reclaim":
            reclaim(args, root, work, old, plan, manifest)
            return
        require(old.is_dir() and not (work / "reclaim-started.json").exists(),
                "The rollback copy is unavailable or reclaim has already started")
        if args.action == "stream":
            write_stream(old, manifest, sys.stdout.buffer)
        else:
            require(args.confirm == args.job, "Pass --confirm with the job ID to roll back")
            rebuild.runtime(args.service,root)
            after = work / "after-rollback"
            require(not after.exists(), "Rollback staging path already exists")
            rebuild.systemctl("stop", args.service)
            try:
                require(rebuild.write_state(root) == rebuild.read(work/"ready.json")["write_state"],
                        "New work has been written. Preserve and merge it before restoring the old databases.")
                for rel in rebuild.COMPONENTS[:2]:
                    rebuild.checkpoint(root,rel)
                rebuild.swap_into_place(root,old,after)
            finally:
                rebuild.systemctl("start",args.service)
            rebuild.health(args.health)
            print("Previous centre state restored")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("plan","apply","stream","reclaim","rollback"):
        part = sub.add_parser(action)
        part.add_argument("--data-dir", type=Path, default=Path("/var/lib/ai2050/center"))
        part.add_argument("--job", required=True)
        part.add_argument("--service", default="ai2050-center.service")
        part.add_argument("--health", default="http://127.0.0.1:5010/api/health")
        part.add_argument("--keep", type=Path, default=Path(__file__).with_name("center_rebuild_keep.json"))
        if action != "plan":
            part.add_argument("--plan-sha", required=True)
        if action in {"reclaim","rollback"}:
            part.add_argument("--confirm", required=True)
        if action == "reclaim":
            mode = part.add_mutually_exclusive_group(required=True)
            mode.add_argument("--proof", type=Path, help="verified backup receipt from fetch")
            mode.add_argument("--discard-old", action="store_true", help="permanently reclaim old files without a backup")
    pull = sub.add_parser("fetch")
    pull.add_argument("--ssh", required=True)
    pull.add_argument("--job", required=True)
    pull.add_argument("--plan-sha", required=True)
    pull.add_argument("--out", required=True, type=Path)
    pull.add_argument("--remote-app", default="/opt/ai2050/app")
    pull.add_argument("--remote-python", default="/opt/ai2050/venv/bin/python")
    pull.add_argument("--data-dir", default="/var/lib/ai2050/center")
    again = sub.add_parser("verify")
    again.add_argument("--archive", required=True, type=Path)
    again.add_argument("--job", required=True)
    again.add_argument("--plan-sha", required=True)
    args = cli.parse_args()
    require(rebuild.JOB.fullmatch(args.job), "Use a simple unique job ID")
    if args.action == "fetch":
        fetch(args)
    elif args.action == "verify":
        proof = verify_local(args.archive, args.job, args.plan_sha)
        print(json.dumps(proof))
    else:
        server(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from None
