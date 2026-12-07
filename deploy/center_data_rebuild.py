"""Prepare, apply, and finish a backed-up retirement of legacy centre test payloads."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
from urllib.request import urlopen

GIB = 2**30
ARCHIVE = Path("research_library/test_archive")
PRIVATE_DB = ARCHIVE / "archive.sqlite3"
DIST_DB = Path("dist.sqlite3")
PRIVATE_OBJECTS = ARCHIVE / "objects"
DIST_OBJECTS = Path("objects")
COMPONENTS = (PRIVATE_DB, DIST_DB, PRIVATE_OBJECTS, DIST_OBJECTS)
SHA = re.compile(r"(?<![\da-f])[\da-f]{64}(?![\da-f])")
RUN_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
JOB = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def read(path):
    return json.loads(path.read_bytes())


def encode(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def write(path, data):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_bytes(encode(data))
    pending.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pretty(size):
    return f"{size / GIB:.2f} GiB"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sql_read(path):
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)


def protected_text(app, data):
    sections = [app / "deploy/workspace_data", data / "workspace"]
    chunks = []
    for folder in sections:
        if folder.is_dir():
            for path in sorted(folder.rglob("*.json")):
                if not path.is_file() or path.is_symlink():
                    continue
                if path.stat().st_size > 32 * 2**20:
                    raise ValueError(f"Review large workspace binding before retirement: {path}")
                chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def make_plan(root, policy, config_text):
    policy_runs = set(policy["private_runs"])
    templates = set(policy["distributed_templates"])
    workspace_refs = set(RUN_TOKEN.findall(config_text))
    workspace_hashes = set(SHA.findall(config_text))
    with closing(sql_read(root / PRIVATE_DB)) as db:
        records = {r[0]: r[1:] for r in db.execute("""
            SELECT r.id,r.state,r.source_run_id,r.final,r.receipt,p.plan
            FROM runs r JOIN preflights p ON p.id=r.preflight_id ORDER BY r.id
        """)}
        require(len(records) == db.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
                "Private run registry has missing preflight records")
        require(policy_runs <= records.keys(), f"Missing explicit private run IDs: {sorted(policy_runs - records.keys())}")
        revisions = {}
        for rid, final, receipt in db.execute("SELECT run_id,final,receipt FROM run_revisions ORDER BY created"):
            revisions.setdefault(rid, []).extend((final or "", receipt or ""))
        object_sizes = dict(db.execute("SELECT sha,size FROM objects"))
    keep = policy_runs | (records.keys() & workspace_refs)
    keep |= {rid for rid, (state, _, _, _, plan) in records.items()
             if state == "running" or "goodfire" in (rid + (plan or "")).casefold()}
    private_pinned = workspace_hashes & object_sizes.keys()
    private_refs = set()
    manifests = {}
    for rid, value in records.items():
        receipt = json.loads(value[3] or "{}")
        for identity in ("manifest_sha256", "receipt_sha256"):
            if receipt.get(identity):
                manifests[receipt[identity]] = rid
        for historical in revisions.get(rid, []):
            old = json.loads(historical or "{}")
            if old.get("receipt_sha256"):
                manifests[old["receipt_sha256"]] = rid
    while True:
        dependency_runs = set()
        for rid in keep:
            _, parent, final, receipt, plan = records[rid]
            if parent:
                require(parent in records, f"Missing source run for {rid}: {parent}")
                dependency_runs.add(parent)
            document = " ".join(v for v in (plan, final, receipt, *revisions.get(rid, [])) if v)
            hashes = set(SHA.findall(document))
            private_refs.update(hashes)
            private_pinned.update(hashes & object_sizes.keys())
            dependency_runs.update(manifests[h] for h in hashes if h in manifests)
            dependency_runs.update(set(RUN_TOKEN.findall(plan or "")) & records.keys())
            for raw in (final, receipt, *revisions.get(rid, [])):
                for obj in json.loads(raw or "{}").get("artifacts", []):
                    if obj.get("availability") == "uploaded":
                        h = obj["sha256"]
                        require(object_sizes.get(h) == obj["size"], f"Missing registered retained object {rid}/{h}")
                        private_pinned.add(h)
        if dependency_runs <= keep:
            break
        keep.update(dependency_runs)

    with closing(sql_read(root / DIST_DB)) as db:
        distributed = list(db.execute("SELECT sha,tm_id,size FROM results ORDER BY sha"))
        active_tasks = [r[0] for r in db.execute("SELECT task_id FROM tasks WHERE status='claimed' AND lease_until>=?", (time.time(),))]
        canary_refs = {r[0] for r in db.execute("SELECT source_sha FROM canary_refs WHERE source_sha IS NOT NULL")}
        linked_work = {r[0] for r in db.execute("""
            SELECT result_sha FROM tasks WHERE work_unit_id IS NOT NULL AND result_sha IS NOT NULL
            UNION SELECT sha FROM result_replicas JOIN tasks USING(task_id) WHERE tasks.work_unit_id IS NOT NULL
        """)}
        passed = {r[0] for r in db.execute("SELECT result_sha FROM audits WHERE status='passed'")}
    pins = passed | linked_work | canary_refs | workspace_hashes | private_pinned | private_refs
    keep_dist = {sha for sha, template, _ in distributed
                 if sha in pins or template in templates or "GOODFIRE" in (template or "").upper()}
    expanded = private_pinned | keep_dist
    # Preserve identical objects even when the live references cross the two storage systems.
    private_pinned.update(expanded & object_sizes.keys())
    private_paths = {h:h for h in object_sizes}
    package_paths = {h:f"{h[:2]}/{h}" for h, _, _ in distributed}
    unregistered_private = set(check_object_store(root, PRIVATE_OBJECTS)) - private_paths.keys()
    unregistered_dist = set(check_object_store(root, DIST_OBJECTS)) - set(package_paths.values())
    for h in keep_dist:
        require(h in package_paths, f"Missing distributed result {h}")
    retained_paths = {str(PRIVATE_OBJECTS):sorted(private_pinned | unregistered_private),
                      str(DIST_OBJECTS):sorted({package_paths[h] for h in keep_dist} | unregistered_dist)}
    retired_paths = {str(PRIVATE_OBJECTS):sorted(set(private_paths) - private_pinned),
                     str(DIST_OBJECTS):sorted(package_paths[h] for h in package_paths.keys() - keep_dist)}
    for base, names in retained_paths.items():
        for name in names:
            path = root / base / name
            require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to((root / base).resolve()),
                    f"Retained object is unavailable: {path}")
    kept_templates = templates | {t for h,t,_ in distributed if h in keep_dist}
    old_templates = sorted({t for _,t,_ in distributed if t} - kept_templates)
    return {"schema": "center_rebuild_plan.v1", "root":str(root), "keep_private_runs":sorted(keep),
            "retire_private_runs":sorted(records.keys() - keep), "retire_distributed":sorted(package_paths.keys() - keep_dist),
            "keep_distributed":sorted(keep_dist), "close_templates":old_templates, "retained_paths":retained_paths,
            "retired_paths":retired_paths, "active_tasks":active_tasks,
            "kept_unregistered_objects":len(unregistered_private) + len(unregistered_dist),
            "retire_nominal_bytes":sum(object_sizes[h] for h in object_sizes.keys() - private_pinned)
                                  + sum(size for h,_,size in distributed if h not in keep_dist)}


def clone_sqlite(source, target):
    with closing(sql_read(source)) as original, closing(sqlite3.connect(target)) as db:
        original.backup(db)
        db.execute("PRAGMA journal_mode=DELETE")
        require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", f"Bad database: {source}")


def filter_database(path, statements):
    with closing(sqlite3.connect(path)) as db, db:
        for statement, ids in statements:
            db.executemany(statement, [(value,) for value in ids])
        require(db.execute("PRAGMA foreign_key_check").fetchone() is None, f"Dangling database relationships: {path}")


def prepare_stage(root, stage, plan):
    for rel in COMPONENTS[:2]:
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        clone_sqlite(root / rel, target)
    retired = plan["retire_private_runs"]
    filter_database(stage / PRIVATE_DB, [
        ("DELETE FROM run_revisions WHERE run_id=?", retired),
        ("DELETE FROM runs WHERE id=?", retired),
        ("DELETE FROM objects WHERE sha=?", plan["retired_paths"][str(PRIVATE_OBJECTS)]),
    ])
    blobs = plan["retire_distributed"]
    filter_database(stage / DIST_DB, [
        ("DELETE FROM result_replicas WHERE sha=?", blobs),
        ("DELETE FROM audits WHERE result_sha=?", blobs),
        ("DELETE FROM private_work_unit_results WHERE sha=?", blobs),
        ("DELETE FROM tasks WHERE result_sha=? AND work_unit_id IS NULL", blobs),
        ("DELETE FROM results WHERE sha=?", blobs),
        ("UPDATE templates SET status='closed' WHERE tm_id=?", plan["close_templates"]),
    ])
    for base, objects in plan["retained_paths"].items():
        (stage / base).mkdir(parents=True, exist_ok=True)
        for name in objects:
            src = root / base / name
            target = stage / base / name
            target.parent.mkdir(parents=True, exist_ok=True)
            require(file_hash(src) == src.name, f"Retained object has wrong content: {src}")
            target.hardlink_to(src)
        for target in (stage / base, *((stage / base).glob("*/") if base == str(DIST_OBJECTS) else ())):
            original = root / target.relative_to(stage)
            copy_access(original, target)
    for rel in COMPONENTS[:2]:
        copy_access(root / rel, stage / rel)


def copy_access(source, target):
    if os.name != "nt":
        stat = source.stat()
        os.chown(target, stat.st_uid, stat.st_gid)
    shutil.copymode(source, target)


def check_object_store(root, rel):
    directory = root / rel
    require(directory.is_dir() and directory.resolve() == directory, f"Unsafe object root: {directory}")
    result = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink() and path.stat().st_dev == directory.stat().st_dev, f"Link or nested volume in {path}")
        if path.is_dir():
            continue
        name = path.relative_to(directory).as_posix()
        if rel == PRIVATE_OBJECTS:
            good = re.fullmatch(r"[0-9a-f]{64}", name)
        else:
            good = re.fullmatch(r"[0-9a-f]{2}/[0-9a-f]{64}", name) and path.parent.name == path.name[:2]
        require(good and path.is_file(), f"Unexpected object: {path}")
        result[name] = path.stat().st_size
    return result


def take_backup(root, cold):
    copied = {}
    for rel in COMPONENTS:
        target = cold / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel in COMPONENTS[:2]:
            clone_sqlite(root / rel, target)
            copied[str(rel)] = file_hash(target)
            continue
        files = check_object_store(root, rel)
        target.mkdir()
        started = last = time.monotonic()
        for i, name in enumerate(files, 1):
            src, dst = root / rel / name, target / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            require(file_hash(dst) == src.name, f"Backup hash does not match: {src}")
            now = time.monotonic()
            if i == 1 or now - last >= 45 or i == len(files):
                elapsed = now - started
                print(f"backup {rel}: {i}/{len(files)}, elapsed {elapsed:.0f}s, "
                      f"remaining ~{elapsed * (len(files) - i) / i:.0f}s", flush=True)
                last = now
        copied[str(rel)] = files
    write(cold / "backup-index.json", copied)
    return copied


def verify_backup(cold, proof, *, hashes=False):
    for rel in COMPONENTS[:2]:
        require(file_hash(cold / rel) == proof[str(rel)], f"Cold database hash differs: {rel}")
    for rel in COMPONENTS[2:]:
        actual = check_object_store(cold, rel)
        require(actual == proof[str(rel)], f"Cold object coverage differs: {rel}")
        if hashes:
            started = last = time.monotonic()
            for i, name in enumerate(actual, 1):
                f = cold / rel / name
                require(file_hash(f) == f.name, f"Cold object hash differs: {f}")
                now = time.monotonic()
                if i == 1 or now - last >= 45 or i == len(actual):
                    elapsed = now - started
                    print(f"read-back {rel}: {i}/{len(actual)}, elapsed {elapsed:.0f}s, "
                          f"remaining ~{elapsed * (len(actual) - i) / i:.0f}s", flush=True)
                    last = now


def release_rollback_copy(rollback, proof):
    stores = {}
    for rel in COMPONENTS[2:]:
        if not (rollback / rel).exists():
            continue
        actual = check_object_store(rollback, rel)
        require(all(proof[str(rel)].get(n) == size for n,size in actual.items()),
                f"Rollback has a file absent from the verified backup: {rel}")
        stores[rel] = actual
    for rel, actual in stores.items():
        files = rollback / rel
        for name in actual:
            (files / name).unlink()
        for path in files.iterdir():
            path.rmdir()
        files.rmdir()
    for rel in COMPONENTS[:2]:
        (rollback / rel).unlink(missing_ok=True)
    for rel in (ARCHIVE, ARCHIVE.parent):
        if (rollback / rel).is_dir():
            (rollback / rel).rmdir()
    rollback.rmdir()


def systemctl(*args):
    return subprocess.check_output(["systemctl", *args], text=True).strip()


def runtime(service, root):
    pid = int(systemctl("show", service, "--property=MainPID", "--value"))
    require(pid > 0, f"{service} must be running at the start")
    paths = [v.split(b"=", 1)[1] for v in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
             if v.startswith(b"AI2050_DIST_DIR=")]
    require(len(paths) == 1 and Path(paths[0].decode()).resolve() == root, "Service data directory differs")
    return Path(systemctl("show", service, "--property=WorkingDirectory", "--value")).resolve(strict=True)


def checkpoint(root, rel):
    with closing(sqlite3.connect(root / rel, timeout=5)) as db:
        require(db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0, f"Active writer for {rel}")
    for suffix in ("-wal", "-shm"):
        require(not Path(str(root / rel) + suffix).exists(), f"Database sidecar remains for {rel}")


def health(url):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=5) as r:
                if json.load(r).get("service") == "ai2050-center":
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise ValueError(f"Centre did not pass its health check: {url}")


def swap_into_place(root, stage, rollback):
    moved = []
    try:
        for rel in COMPONENTS:
            old = rollback / rel
            old.parent.mkdir(parents=True, exist_ok=True)
            moved.append(rel)
            (root / rel).rename(old)
            (stage / rel).rename(root / rel)
    except BaseException:
        for rel in reversed(moved):
            if not (rollback / rel).exists():
                continue
            if (root / rel).exists():
                (root / rel).rename(stage / rel)
            (rollback / rel).rename(root / rel)
        raise


@contextmanager
def lock_job(root):
    import fcntl
    with (root / ".center-rebuild.lock").open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify_live(root, plan):
    with closing(sql_read(root / PRIVATE_DB)) as db:
        actual = {r[0] for r in db.execute("SELECT id FROM runs")}
        require(set(plan["keep_private_runs"]) <= actual, "Retained private runs are missing")
        require(actual.isdisjoint(plan["retire_private_runs"]), "Retired private runs are still active")
    with closing(sql_read(root / DIST_DB)) as db:
        actual = {r[0] for r in db.execute("SELECT sha FROM results")}
        require(set(plan["keep_distributed"]) <= actual, "Retained packages are missing")
        require(actual.isdisjoint(plan["retire_distributed"]), "Retired distributed results are still active")
    for base, names in plan["retained_paths"].items():
        for name in names:
            f = root / base / name
            require(f.is_file() and not f.is_symlink(), f"Missing retained file: {f}")


def write_state(root):
    """Compare execution state for rollback. Read counters and session timestamps can change."""
    statements = {
        PRIVATE_DB: ("SELECT * FROM runs ORDER BY id", "SELECT * FROM preflights ORDER BY id",
                     "SELECT * FROM uploads ORDER BY id", "SELECT sha,size FROM objects ORDER BY sha"),
        DIST_DB: ("SELECT * FROM tasks ORDER BY task_id", "SELECT * FROM templates ORDER BY tm_id",
                  "SELECT sha,size FROM results ORDER BY sha", "SELECT * FROM audits ORDER BY result_sha",
                  "SELECT * FROM result_replicas ORDER BY rowid", "SELECT user_id,username,role,disabled FROM users ORDER BY user_id"),
    }
    result = {}
    for rel, queries in statements.items():
        with closing(sql_read(root / rel)) as db:
            result[str(rel)] = hashlib.sha256(encode([db.execute(q).fetchall() for q in queries])).hexdigest()
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("plan","apply","reclaim","rollback"))
    cli.add_argument("--data-dir", required=True, type=Path)
    cli.add_argument("--cold-root", required=True, type=Path, help="existing directory on a separate filesystem")
    cli.add_argument("--job", required=True)
    cli.add_argument("--keep", type=Path, default=Path(__file__).with_name("center_rebuild_keep.json"))
    cli.add_argument("--service", default="ai2050-center.service")
    cli.add_argument("--health", default="http://127.0.0.1:5010/api/health")
    cli.add_argument("--reviewed-sha", help="SHA-256 of the exact reviewed plan")
    cli.add_argument("--confirm-reclaim", help="retype the job identifier after independent online verification")
    cli.add_argument("--confirm-rollback", help="retype the job identifier before rolling back an unused installation")
    args = cli.parse_args()
    require(JOB.fullmatch(args.job), "Use a plain, unique job identifier")
    root, cold_root = args.data_dir.resolve(strict=True), args.cold_root.resolve(strict=True)
    app = runtime(args.service, root)
    require(all((root / rel).resolve(strict=True) == root / rel and (root / rel).stat().st_dev == root.stat().st_dev
                for rel in COMPONENTS), "This cutover requires the four hot components on the same local filesystem")
    require(cold_root.is_dir() and cold_root.stat().st_dev != root.stat().st_dev and not cold_root.is_relative_to(root),
            "Cold root must be on an independent mounted filesystem outside the centre directory")
    job = cold_root / args.job
    plan_path = job / "plan.json"
    rollback = root / f".rebuild-{args.job}-old"
    stage = root / f".rebuild-{args.job}-stage"
    if args.stage == "plan":
        plan = make_plan(root, read(args.keep), protected_text(app, root))
        job.mkdir(mode=0o700)
        write(plan_path, plan)
        print(f"planned {len(plan['retire_private_runs'])} private runs and {len(plan['retire_distributed'])} result packages; "
              f"logical retired bytes {pretty(plan['retire_nominal_bytes'])}; active leases {len(plan['active_tasks'])}")
        print(f"plan={plan_path}\nreviewed-sha={file_hash(plan_path)}", flush=True)
        return
    with lock_job(root):
        require(job.is_dir() and job.resolve() == job and not plan_path.is_symlink(), "Unsafe cold job directory")
        require(args.reviewed_sha == file_hash(plan_path), "Review the unchanged plan and pass its SHA-256")
        plan = read(plan_path)
        require(plan["root"] == str(root), "Plan belongs to a different installation")
        cold = job / "backup"
        if args.stage == "rollback":
            require(args.confirm_rollback == args.job, "Confirm rollback with the job identifier")
            require(rollback.is_dir() and rollback.resolve() == rollback, "Online rollback copies were already removed or not prepared")
            log = read(job / "live-verified.json")
            after = root / f".rebuild-{args.job}-after-rollback"
            require(not after.exists(), f"Move the previous rollback staging directory first: {after}")
            systemctl("stop", args.service)
            try:
                require(write_state(root) == log["cutover_write_state"], "New work exists after cutover; merge it before offline restoration")
                for rel in COMPONENTS[:2]:
                    checkpoint(root, rel)
                swap_into_place(root,rollback,after)
            finally:
                systemctl("start", args.service)
            health(args.health)
            write(job / "rolled-back.json", {"utc":datetime.now(timezone.utc).isoformat()})
            return
        if args.stage == "reclaim":
            require(args.confirm_reclaim == args.job, "Pass --confirm-reclaim with the job ID after online verification")
            require((job / "live-verified.json").is_file(), "Complete apply and live verification first")
            require(rollback.is_dir() and rollback.resolve() == rollback, "Rollback directory unavailable")
            health(args.health)
            verify_live(root, plan)
            proof = read(cold / "backup-index.json")
            require(file_hash(cold / "backup-index.json") == read(job / "live-verified.json")["backup_index_sha256"],
                    "Cold backup index changed")
            verify_backup(cold, proof, hashes=True)
            before = shutil.disk_usage(root).free
            release_rollback_copy(rollback, proof)
            write(job / "reclaimed.json", {"utc":datetime.now(timezone.utc).isoformat(),
                  "actual_free_change_bytes":shutil.disk_usage(root).free - before})
            print(f"data volume free: {pretty(shutil.disk_usage(root).free)}", flush=True)
            return
        require(not any(p.exists() for p in (cold,stage,rollback)), "An earlier attempt exists. Inspect it and use a new job ID.")
        require(shutil.disk_usage(root).free >= 512 * 2**20, "Leave at least 512 MiB for transaction staging")
        needed = sum(sum(check_object_store(root, rel).values()) for rel in COMPONENTS[2:])
        needed += sum((root / rel).stat().st_size for rel in COMPONENTS[:2]) + GIB
        require(shutil.disk_usage(cold_root).free >= needed, f"Cold backup needs {pretty(needed)} free")
        systemctl("stop", args.service)
        switched = False
        try:
            require(int(systemctl("show", args.service, "--property=MainPID", "--value")) == 0, "Centre did not stop")
            require(make_plan(root, read(args.keep), protected_text(app,root)) == plan and not plan["active_tasks"],
                    "Source inventory changed or leases remain. Make and review a fresh plan.")
            for rel in COMPONENTS[:2]:
                checkpoint(root, rel)
            cold.mkdir(mode=0o700)
            take_backup(root,cold)
            stage.mkdir()
            prepare_stage(root,stage,plan)
            swap_into_place(root,stage,rollback)
            switched = True
            cutover_state = write_state(root)
            systemctl("start", args.service)
            health(args.health)
            verify_live(root,plan)
            write(job / "live-verified.json", {"utc":datetime.now(timezone.utc).isoformat(),
                  "backup_index_sha256":file_hash(cold / "backup-index.json"),"cutover_write_state":cutover_state})
            print("Cutover verified. Run functional checks, then use reclaim to release the old hot copies.", flush=True)
        except BaseException:
            if switched:
                systemctl("stop", args.service)
                for rel in COMPONENTS[:2]:
                    checkpoint(root, rel)
                failed = root / f".rebuild-{args.job}-failed"
                swap_into_place(root,rollback,failed)
            systemctl("start", args.service)
            raise


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
