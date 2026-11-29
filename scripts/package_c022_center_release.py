"""Build the C022 privacy release from the exact previously shipped centre."""

import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

from build_center_release import ROOT, import_closure, write_archive
from install_c022_registry import registry_updates
from storage_policy import checked_dir, pack_target, staging_file


BASE = "ai2050-center-1.0.52"
BASE_SHA = "36d89b6bad6902da5d2c99c25076aee029c2df264039b2bba47594a7754f4a7e"
VERSION = "1.0.53"
PATCH_FILES = (
    "deploy/distributed_service.py", "deploy/datapack.py", "deploy/platform_service.py",
    "deploy/snapshot_worker.py", "deploy/research_library.py", "deploy/upgrade_center.sh",
    "deploy/README_FLEET.md",
)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_base(base, stage):
    with tarfile.open(base, "r:gz") as archive:
        paths = []
        for item in archive:
            directory, separator, relative = item.name.partition("/")
            dst = stage / relative
            if directory != BASE or not separator or not dst.resolve().is_relative_to(stage) or not item.isfile():
                raise ValueError(f"Unexpected base member: {item.name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as source, dst.open("xb") as target:
                shutil.copyfileobj(source, target)
            paths.append(relative)
        return paths


def main():
    if (ROOT / "VERSION").read_text().strip() != VERSION:
        raise ValueError("源代码版本与发布版本不同")
    base = ROOT / "release/center-1.0.52" / (BASE + ".tar.gz")
    if file_sha(base) != BASE_SHA:
        raise ValueError("1.0.52 正式包 SHA-256 不匹配")
    approval = ROOT / "tests/gpt5/result/fleet_work_unit_approval_v1/c022-authorized"
    decision = json.loads((approval / "approval-decision.private.json").read_bytes())
    contracts = {item["contract_id"]: item["canonical_sha256"] for item in decision["contracts"]}
    out = checked_dir(ROOT / "release/center-1.0.53", 25 * 1024**2, operation="C022 正式中心发布包")
    scratch = checked_dir(ROOT / "tests/gpt5_temp", 100 * 1024**2, operation="正式中心隔离打包")
    name = f"ai2050-center-{VERSION}"
    version_bytes = f"{VERSION}\n".encode()
    with tempfile.TemporaryDirectory(prefix="center-c022-", dir=scratch) as folder:
        stage = Path(folder).resolve()
        names = stage_base(base, stage)
        old_manifest = json.loads((stage / "RELEASE_MANIFEST.json").read_bytes())
        names.remove("RELEASE_MANIFEST.json")
        if set(names) != set(old_manifest["files"]) or any(
                file_sha(stage / path) != sha for path, sha in old_manifest["files"].items()):
            raise ValueError("正式基包与原清单不符")
        for path in PATCH_FILES:
            if path not in names:
                raise ValueError(path)
            (stage / path).write_bytes((ROOT / path).read_bytes().replace(b'\r\n', b'\n'))
        for target, content in registry_updates(stage, approval).items():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            relative = target.relative_to(stage).as_posix()
            if relative not in names:
                names.append(relative)
        if any(file_sha(stage / "ai2050_research_os/contracts" / (cid + ".json")) != sha
               for cid, sha in contracts.items()):
            raise ValueError("随包合同与签准哈希不符")
        members = [(stage / path, path) for path in names]
        missing, _ = import_closure([p for p, _ in members], stage)
        if missing:
            raise ValueError("\n".join(sorted(missing)))
        manifest = {
            **old_manifest, "name": name, "version": VERSION, "previous_version": "1.0.52",
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "base_release_sha256": BASE_SHA,
            "required_runnable_contracts": contracts,
            "files": {path: hashlib.sha256(version_bytes).hexdigest() if path == "VERSION"
                      else file_sha(p) for p, path in members},
        }
        target = pack_target(out / (name + ".tar.gz"), sum(p.stat().st_size for p, _ in members), len(members))
        with staging_file(target) as partial, tarfile.open(partial, "w:gz") as archive:
            write_archive(archive, members, name, manifest, version_bytes)
        (out / "upgrade_center.sh").write_bytes((stage / "deploy/upgrade_center.sh").read_bytes())
    sha = file_sha(target)
    target.with_suffix(target.suffix + ".sha256").write_bytes(f"{sha}  {target.name}\n".encode())
    print(f"{target.name} · SHA-256 {sha}")


if __name__ == "__main__":
    main()
