"""Install the two approved C022 records into a running 1.0.52 centre."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from urllib.request import urlopen


IDS = ("EXP-C022-WP01-001", "EXP-C022-WP02-001")


def read(path):
    return json.loads(path.read_bytes())


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def within(root, name):
    path = root / name
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"部署路径越界或含符号链接：{path}")
    return path


def registry_updates(app, package):
    if (app / "VERSION").read_text(encoding="utf-8").strip() != "1.0.52":
        raise ValueError("仅适用于正式中心 1.0.52")
    index = read(package / "registry-additions.json")
    if tuple(row["id"] for row in index["contracts"]) != IDS or index["campaign"]["id"] != "C022":
        raise ValueError("数据包只能安装 C022 的两份合同")
    root = within(app, "ai2050_research_os")
    puzzles = {row["id"] for row in read(within(root, "registry/puzzles.json"))}
    if not set(index["campaign"]["puzzle_ids"]) <= puzzles:
        raise ValueError("正式 Registry 缺 C022 所需的 Puzzle")
    updates = {}
    for row, max_hours in zip(index["contracts"], (0.25, 2.0)):
        name = row["id"] + ".json"
        raw = within(package, "contracts/" + name).read_bytes()
        contract = json.loads(raw)
        target = within(root, "contracts/" + name)
        if (row["path"] != "contracts/" + name or row["status"] != "ready"
                or row["run_ready"] is not True or row["campaign_id"] != "C022"
                or contract["experiment_id"] != row["id"] or contract["campaign_id"] != "C022"
                or contract["status"] != "ready" or contract["frozen_artifacts"]["readiness"] != "run_ready"
                or contract["budget"]["max_runs"] != 1
                or contract["budget"]["max_gpu_hours"] != max_hours
                or hashlib.sha256(raw).hexdigest() != row["contract_sha256"]):
            raise ValueError(f"合同身份、预算或哈希不一致：{name}")
        if target.is_file():
            if target.read_bytes() != raw:
                raise ValueError(f"已有同编号的不同合同：{name}")
        else:
            updates[target] = raw
    registers = (("campaigns", [index["campaign"]]), ("contracts", index["contracts"]))
    for registry, additions in registers:
        target = within(root, f"registry/{registry}.json")
        rows = read(target)
        current = {row["id"]: row for row in rows}
        if len(current) != len(rows):
            raise ValueError(f"原 Registry 有重复编号：{registry}")
        for row in additions:
            if row["id"] in current and current[row["id"]] != row:
                raise ValueError(f"已有不同的 Registry 记录：{row['id']}")
        merged = rows + [row for row in additions if row["id"] not in current]
        if merged != rows:
            updates[target] = encode(merged)
    return updates


def replace(target, raw):
    target.parent.mkdir(exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".c022-", dir=target.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists():
            attrs = target.stat()
            if hasattr(os, "chown") and os.geteuid() == 0:
                os.chown(tmp, attrs.st_uid, attrs.st_gid)
            os.chmod(tmp, stat.S_IMODE(attrs.st_mode))
        else:
            os.chmod(tmp, 0o644)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def apply(app, updates, after_apply):
    if not updates:
        after_apply()
        print("C022 已安装，相同数据无需写入。")
        return
    backup = within(app, "ai2050_research_os/.c022-backup-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    backup.mkdir(mode=0o700)
    originals = {path: path.read_bytes() if path.exists() else None for path in updates}
    for path, raw in originals.items():
        if raw is not None:
            shutil.copy2(path, backup / path.name)
    (backup / "changed.json").write_bytes(encode([str(path.relative_to(app)) for path in updates]))
    applied = []
    try:
        for path, raw in updates.items():
            replace(path, raw)
            applied.append(path)
        after_apply()
    except BaseException:
        for path in reversed(applied):
            before = originals[path]
            if before is None:
                path.unlink()
            else:
                replace(path, before)
        raise
    print(f"C022 两份合同已进入正式 Registry。备份目录：{backup}")


def verify_live(port, approved):
    def get(endpoint):
        with urlopen(f"http://127.0.0.1:{port}/api/{endpoint}", timeout=10) as response:
            return json.load(response)

    health = get("health")
    if health.get("service") != "ai2050-center" or health.get("version") != "1.0.52":
        raise ValueError("本机运行的正式服务不是 1.0.52")
    if get("fleet/state").get("external_participation") is not False:
        raise ValueError("必须确认外部参与关闭")
    if approved:
        ready = {row["contract_id"]: row["contract_sha256"] for row in get("research/work-units")["runnable_contracts"]}
        if any(ready.get(row["id"]) != row["contract_sha256"] for row in approved):
            raise ValueError("运行中的中心未读回两份定版合同")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", default="ai2050-center.service")
    parser.add_argument("--port", type=int, default=5010)
    parser.add_argument("--check", action="store_true", help="只检查文件和服务，不写入")
    args = parser.parse_args()
    directory = subprocess.check_output(
        ["systemctl", "show", "--property=WorkingDirectory", "--value", args.service], text=True
    ).strip()
    if not Path(directory).is_absolute():
        raise ValueError("systemd 未返回有效工作目录")
    app = Path(directory).resolve(strict=True)
    package = Path(__file__).resolve().parent
    verify_live(args.port, [])
    updates = registry_updates(app, package)
    print(f"正式程序目录：{app}。需要写入 {len(updates)} 个 Registry 或合同文件。")
    if not args.check:
        approved = read(package / "registry-additions.json")["contracts"]
        apply(app, updates, lambda: verify_live(args.port, approved))


if __name__ == "__main__":
    main()
