"""Exercise the C022 payload against the published 1.0.52 Registry in isolation."""

import os
from pathlib import Path
import tarfile
import tempfile
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from prepare_c022_registry_install import OUT, ROOT, checked_dir, read
from scripts.install_c022_registry import apply, registry_updates
from deploy import distributed_service as center


def unpack_members(archive, target, names, prefix=""):
    with tarfile.open(archive, "r:gz") as source:
        for name in names:
            entry = source.getmember(prefix + name)
            if not entry.isfile():
                raise ValueError(name)
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.extractfile(entry).read())


def main():
    scratch = checked_dir(ROOT / "tests/gpt5_temp", 16 * 1024**2, operation="C022 Registry 隔离验收")
    with tempfile.TemporaryDirectory(prefix="c022-registry-", dir=scratch) as folder:
        app = Path(folder) / "app"
        base = ROOT / "release/center-1.0.52/ai2050-center-1.0.52.tar.gz"
        names = ["VERSION"] + [f"ai2050_research_os/registry/{name}.json" for name in
                               ("contracts", "campaigns", "puzzles", "language_graph_targets")]
        unpack_members(base, app, names, prefix="ai2050-center-1.0.52/")
        registry = app / "ai2050_research_os/registry"
        preserved = {name: read(registry / (name + ".json")) for name in ("contracts", "campaigns")}
        package = Path(folder) / "payload"
        delivery = ROOT / "release/center-c022-registry/ai2050-center-1.0.52-c022-registry.tar.gz"
        members = ["install_c022_registry.py", "registry-additions.json",
                   "contracts/EXP-C022-WP01-001.json", "contracts/EXP-C022-WP02-001.json"]
        with tarfile.open(delivery) as archive:
            assert archive.getnames() == members
        unpack_members(delivery, package, members)
        updates = registry_updates(app, package)
        assert len(updates) == 4
        center._RESEARCH_OS = app / "ai2050_research_os"
        center._DATA_DIR = Path(folder) / "center-db"
        api = FastAPI()
        api.include_router(center.router)

        def fail():
            raise ValueError("forced readback failure")

        try:
            apply(app, updates, fail)
        except ValueError as exc:
            assert str(exc) == "forced readback failure"
        else:
            raise AssertionError("readback failure did not propagate")
        assert registry_updates(app, package) == updates
        source = OUT / "c022-authorized"
        with patch.object(center, "_db", center._init_db), TestClient(api) as client:
            def check_readback():
                ready = client.get("/api/research/work-units").json()["runnable_contracts"]
                expected = read(source / "approval-decision.private.json")["contracts"]
                assert {row["contract_id"]: row["contract_sha256"] for row in ready} == {
                    row["contract_id"]: row["canonical_sha256"] for row in expected}

            assert not client.get("/api/research/work-units").json()["runnable_contracts"]
            apply(app, updates, check_readback)
            assert registry_updates(app, package) == {}
            for name, original in preserved.items():
                assert read(registry / (name + ".json"))[:len(original)] == original
            for lane in ("goodfire", "colour-memory"):
                template = read(source / lane / "template-registration.json")
                registered = client.post("/api/templates", json=template,
                                         headers={"X-Admin-Token": os.environ["AI2050_DIST_ADMIN_TOKEN"]})
                assert registered.status_code == 200, registered.text
                unit = center.ResearchWorkUnitIn(**read(source / lane / "distributed-work-unit.json"))
                binding = center.prepare_research_work_unit(unit)
                assert binding["template_design_sha"] == registered.json()["design_sha"]
            assert not client.get("/api/research/work-units").json()["work_units"]
        center._conn.close()
        center._conn = None
    print("1.0.52 隔离验收通过：保留原 Registry，失败回滚，幂等安装，两份适配器与 Work Unit 验证通过。")


if __name__ == "__main__":
    main()
