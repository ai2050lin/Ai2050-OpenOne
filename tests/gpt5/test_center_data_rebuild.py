"""Isolated fixtures for dependency retention, staged cutover and backup verification."""
from contextlib import closing, nullcontext
import hashlib
import json
import io
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.center_data_rebuild import (ARCHIVE, DIST_DB, DIST_OBJECTS, PRIVATE_DB, PRIVATE_OBJECTS,
                                        file_hash, make_plan, prepare_stage, release_rollback_copy, swap_into_place,
                                        take_backup, verify_backup, verify_live, write)
from deploy.storage_policy import checked_dir
from deploy.center_single_disk_cleanup import backup_manifest, fetch, server, validate_manifest, verify_local, write_stream
from deploy.activate_goodfire_35b import ANCHOR, ROUTE, patch_app


class RebuildTests(unittest.TestCase):
    def setUp(self):
        base = checked_dir(ROOT / "tests/gpt5_temp", 4*2**20, operation="隔离中心归档测试")
        self.temp = tempfile.TemporaryDirectory(prefix="rebuild-fixture-", dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / ARCHIVE).mkdir(parents=True)
        self.current = self.put(PRIVATE_OBJECTS, b"current Goodfire evidence")
        self.historical = self.put(PRIVATE_OBJECTS, b"old Goodfire receipt only")
        self.shared = self.put(PRIVATE_OBJECTS, b"source shared by a kept and an archived run")
        self.old = self.put(PRIVATE_OBJECTS, b"unreferenced old evidence after retirement")
        self.orphan = self.put(PRIVATE_OBJECTS, b"orphan object stays")
        self.passed = self.put(DIST_OBJECTS, b"audited distributed package")
        self.package = self.put(DIST_OBJECTS, b"linked from a Goodfire plan by content hash")
        self.dist_old = self.put(DIST_OBJECTS, b"old distributed package")
        self.policy = {"private_runs":["goodfire-study"],"distributed_templates":[]}

        with closing(sqlite3.connect(self.root / PRIVATE_DB)) as db, db:
            db.executescript("""
                CREATE TABLE runs(id,state,source_run_id,final,receipt,preflight_id);
                CREATE TABLE preflights(id,plan);
                CREATE TABLE run_revisions(run_id,created,final,receipt);
                CREATE TABLE objects(sha,size);
            """)
            for rid, (parent, files, text) in {
                "goodfire-study":("source-run",[self.current,self.shared], self.package[0]),
                "source-run":("",[self.shared],"source"),
                "old-study":("",[self.old,self.shared],"ordinary exploration"),
            }.items():
                db.execute("INSERT INTO preflights VALUES (?,?)",(rid,json.dumps({"text":text})))
                db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?)",(rid,"completed",parent,self.receipt(files),"{}",rid))
            db.execute("INSERT INTO run_revisions VALUES (?,?,?,?)",
                       ("goodfire-study",1,self.receipt([self.historical]),"{}"))
            db.executemany("INSERT INTO objects VALUES (?,?)",(self.current,self.historical,self.shared,self.old))
        with closing(sqlite3.connect(self.root / DIST_DB)) as db, db:
            db.executescript("""
                CREATE TABLE results(sha,tm_id,size);
                CREATE TABLE templates(tm_id,status);
                CREATE TABLE canary_refs(source_sha);
                CREATE TABLE audits(result_sha,status);
                CREATE TABLE tasks(task_id,work_unit_id,result_sha,status,lease_until);
                CREATE TABLE result_replicas(sha,task_id);
                CREATE TABLE private_work_unit_results(sha);
            """)
            for (h,size),term in ((self.passed,"PASSED"),(self.package,"PARENT"),(self.dist_old,"EXPERIMENT")):
                db.execute("INSERT INTO results VALUES (?,?,?)",(h,term,size))
                db.execute("INSERT INTO templates VALUES (?,?)",(term,"open"))
            db.execute("INSERT INTO audits VALUES (?,?)",(self.passed[0],"passed"))

    def put(self, directory, raw):
        h = hashlib.sha256(raw).hexdigest()
        base = self.root / directory
        if directory == DIST_OBJECTS:
            base /= h[:2]
        base.mkdir(parents=True, exist_ok=True)
        (base / h).write_bytes(raw)
        return h,len(raw)

    @staticmethod
    def receipt(tuples):
        return json.dumps({"artifacts":[{"sha256":h,"availability":"uploaded","size":n} for h,n in tuples]})

    def test_history_parent_and_cross_store_binding_survive_cutover(self):
        plan = make_plan(self.root,self.policy,"")
        self.assertEqual(plan["retire_private_runs"],["old-study"])
        self.assertEqual(plan["retire_distributed"],[self.dist_old[0]])
        self.assertEqual(plan["close_templates"],["EXPERIMENT"])
        self.assertEqual(plan["kept_unregistered_objects"],1)
        self.assertEqual(plan["retired_paths"][str(PRIVATE_OBJECTS)],[self.old[0]])
        backup = self.root / "backup"
        backup.mkdir()
        proof = take_backup(self.root,backup)
        verify_backup(backup,proof,hashes=True)
        stage = self.root / "stage"
        prepare_stage(self.root,stage,plan)
        old = self.root / "prev"
        swap_into_place(self.root,stage,old)
        verify_live(self.root,plan)
        for h,_ in (self.current,self.historical,self.shared,self.orphan):
            self.assertTrue((self.root / PRIVATE_OBJECTS / h).is_file())
        self.assertFalse((self.root / PRIVATE_OBJECTS / self.old[0]).exists())
        self.assertTrue((old / PRIVATE_OBJECTS / self.old[0]).is_file())
        self.assertTrue((backup / PRIVATE_OBJECTS / self.old[0]).is_file())
        release_rollback_copy(old,proof)
        verify_live(self.root,plan)
        self.assertFalse(old.exists())
        self.assertTrue((backup / PRIVATE_OBJECTS / self.old[0]).is_file())
        shutil.copyfile(backup / PRIVATE_OBJECTS / self.orphan[0],backup / PRIVATE_OBJECTS / self.old[0])
        with self.assertRaises(ValueError):
            verify_backup(backup,proof,hashes=True)

    def test_missing_kept_historical_file_blocks_retirement(self):
        (self.root / PRIVATE_OBJECTS / self.historical[0]).unlink()
        with self.assertRaisesRegex(ValueError,"Retained object is unavailable"):
            make_plan(self.root,self.policy,"")

    def test_missing_kept_run_blocks_retirement(self):
        with self.assertRaisesRegex(ValueError,"Missing explicit private run"):
            make_plan(self.root,{"private_runs":["missing"],"distributed_templates":[]},"")

    def test_single_disk_backup_proof_requires_complete_verified_bytes(self):
        job = "one-disk"
        plan = "f"*64
        empty_sha, _ = self.put(PRIVATE_OBJECTS, b"")
        manifest = backup_manifest(self.root,job,plan)
        empty_row = next(item for item in manifest["files"] if item["sha256"] == empty_sha)
        self.assertEqual(empty_row["bytes"], 0)
        stream = io.BytesIO()
        write_stream(self.root,manifest,stream)
        packed = self.root / "remote-cold-backup.tar"
        packed.write_bytes(stream.getvalue())
        proof = verify_local(packed,job,plan)
        self.assertEqual(proof["files"],len(manifest["files"]))
        with self.assertRaisesRegex(ValueError,"different cleanup plan"):
            verify_local(packed,job,"a"*64)
        with self.assertRaisesRegex(ValueError,"Unexpected backup member"):
            validate_manifest({**manifest,"files":[*manifest["files"],
                              {"name":"../x","bytes":2,"sha256":"f"*64}]},job,plan)
        with self.assertRaisesRegex(ValueError, "duplicate cold manifest member"):
            validate_manifest({**manifest, "files": [*manifest["files"], empty_row]}, job, plan)
        for payload, reason in (([dict(row, bytes=0) if row["sha256"] == self.current[0] else row
                                  for row in manifest["files"]], "empty-content hash differs"),
                                ([dict(manifest["files"][0], bytes=0), *manifest["files"][1:]], "Empty rollback database")):
            with self.assertRaisesRegex(ValueError, reason):
                validate_manifest({**manifest, "files": payload}, job, plan)
        raw = stream.getvalue()
        self.assertIn(b"current Goodfire evidence",raw)
        packed.write_bytes(raw.replace(b"current Goodfire evidence",b"Current Goodfire evidence"))
        with self.assertRaisesRegex(ValueError,"Corrupt backup member"):
            verify_local(packed,job,plan)

    def test_installation_activation_is_narrow_and_idempotent(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                old = ("import os\ndef setup(app):\n" + ANCHOR).replace("\n", newline).encode()
                new = patch_app(old)
                self.assertEqual(new, old + ROUTE.replace("\n", newline).encode())
                self.assertEqual(patch_app(new), new)
        with self.assertRaisesRegex(ValueError,"entrypoint differs"):
            patch_app(b"import os\n")
        with self.assertRaisesRegex(ValueError,"entrypoint differs"):
            patch_app(("import os\ndef setup(app):\n" + ANCHOR + ANCHOR.replace("\n", "\r\n")).encode())

    def test_workstation_keeps_binary_ssh_stream_and_proof(self):
        plan = "a"*64
        header = backup_manifest(self.root,"stream",plan)
        wire = io.BytesIO()
        write_stream(self.root,header,wire)
        out = self.root / "download.tar"
        args = SimpleNamespace(ssh="admin@centre", remote_app="/opt/ai2050/app",
                               remote_python="/opt/ai2050/venv/bin/python",data_dir="/var/lib/ai2050/center",
                               job="stream",plan_sha=plan,out=out)
        with patch("deploy.center_single_disk_cleanup.subprocess.Popen") as launch:
            ssh = launch.return_value.__enter__.return_value
            ssh.stdout = io.BytesIO(wire.getvalue())
            ssh.wait.return_value = 0
            fetch(args)
        self.assertEqual(out.read_bytes(),wire.getvalue())
        proof = json.loads(out.with_name(out.name+".proof.json").read_bytes())
        self.assertEqual(proof["tar_sha256"],hashlib.sha256(wire.getvalue()).hexdigest())

    def quarantine_for_reclaim(self):
        job = "discard"
        work = self.root / ".single-disk-rebuild" / job
        stage = work / "stage"
        old = work / "old"
        stage.mkdir(parents=True)
        plan = make_plan(self.root, self.policy, "")
        write(work / "plan.json", plan)
        prepare_stage(self.root, stage, plan)
        swap_into_place(self.root, stage, old)
        plan_sha = file_hash(work / "plan.json")
        write(work / "backup-manifest.json", backup_manifest(old, job, plan_sha))
        write(work / "ready.json", {})
        keep = work / "keep.json"
        write(keep, self.policy)
        args = SimpleNamespace(action="reclaim", data_dir=self.root, job=job, confirm=job, plan_sha=plan_sha,
                               proof=None, discard_old=True, keep=keep, service="fixture", health="fixture")
        for name, options in (("lock_job", {"side_effect": lambda _: nullcontext()}), ("runtime", {}), ("health", {})):
            handle = patch(f"deploy.center_single_disk_cleanup.rebuild.{name}", **options)
            handle.start()
            self.addCleanup(handle.stop)
        return args, work, old

    def test_discard_has_no_backup_proof_and_keeps_shared_objects(self):
        args, work, old = self.quarantine_for_reclaim()
        write(args.keep, {**self.policy, "private_runs": ["goodfire-study", "old-study"]})
        with self.assertRaisesRegex(ValueError, "omits a current protected run"):
            server(args)
        self.assertFalse((work / "reclaim-started.json").exists())
        write(args.keep, self.policy)
        shared = self.root / PRIVATE_OBJECTS / self.shared[0]
        shared.unlink()
        shared.write_bytes(b"damage")
        with self.assertRaisesRegex(ValueError, "Retained object differs"):
            server(args)
        self.assertTrue((old / PRIVATE_OBJECTS / self.old[0]).is_file())
        shared.unlink()
        shared.hardlink_to(old / PRIVATE_OBJECTS / self.shared[0])
        server(args)
        self.assertFalse(old.exists())
        self.assertEqual(file_hash(shared), self.shared[0])
        receipt = json.loads((work / "reclaimed.json").read_bytes())
        self.assertEqual(receipt["mode"], "discard_without_backup")
        self.assertIsNone(receipt["archive_proof"])
        server(args)

    def test_interrupted_discard_blocks_rollback_and_resumes(self):
        args, work, old = self.quarantine_for_reclaim()

        def interrupted(path, _):
            (path / PRIVATE_OBJECTS / self.old[0]).unlink()
            raise OSError("interrupted")

        with patch("deploy.center_single_disk_cleanup.rebuild.release_rollback_copy", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                server(args)
        self.assertFalse((work / "reclaimed.json").exists())
        args.action = "rollback"
        with self.assertRaisesRegex(ValueError, "reclaim has already started"):
            server(args)
        args.action = "reclaim"
        server(args)
        self.assertFalse(old.exists())

    def test_reclaim_ready_job_with_a_registered_empty_object(self):
        empty = self.put(PRIVATE_OBJECTS, b"")
        with closing(sqlite3.connect(self.root / PRIVATE_DB)) as db, db:
            db.execute("INSERT INTO objects VALUES (?,?)", empty)
            db.execute("UPDATE runs SET final=? WHERE id='old-study'", (self.receipt([self.old, self.shared, empty]),))
        args, work, old = self.quarantine_for_reclaim()
        self.assertTrue((old / PRIVATE_OBJECTS / empty[0]).is_file())
        manifest_before = (work / "backup-manifest.json").read_bytes()
        plan_before = (work / "plan.json").read_bytes()
        server(args)
        self.assertFalse(old.exists())
        self.assertEqual((work / "backup-manifest.json").read_bytes(), manifest_before)
        self.assertEqual((work / "plan.json").read_bytes(), plan_before)
        self.assertEqual(file_hash(self.root / PRIVATE_OBJECTS / self.shared[0]), self.shared[0])


if __name__ == "__main__":
    unittest.main()
