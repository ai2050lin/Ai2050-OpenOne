"""Entry point of the manually uploaded web workbench update zip."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from urllib.request import build_opener, HTTPRedirectHandler
from zipfile import ZipFile

RESOURCE = "qwen14-b36-cross-layer-v1"
SCHEMA = "workspace_cross_layer_replay.v1"
RELEASE = "2026-11-09-082204"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bundle(path):
    with ZipFile(path) as archive:
        members = archive.namelist()
        require(len(set(members)) == len(members), "更新包有重复文件")
        manifest = json.loads(archive.read("manifest.json"))
        require(manifest["schema"] == "ai2050-workbench-update.v1", "无法识别更新包格式")
        expected = manifest["files"]
        require(set(members) == {*expected, "manifest.json", "__main__.py"}, "更新包文件列表不一致")
        require(all(name in ("resource.json", "resource-entry.json", "web/index.html", "web/annotation.html")
                    or re.fullmatch(r"web/assets/[A-Za-z0-9_.-]+", name) for name in expected),
                "更新包含有未知路径")
        require(sum(item.file_size for item in archive.infolist()) <= 32*2**20, "更新包解压尺寸超出预期")
        files = {name: archive.read(name) for name in expected}
        require(all(digest(value) == expected[name] for name, value in files.items()), "更新包校验失败")
    replay = json.loads(files["resource.json"])
    entry = json.loads(files["resource-entry.json"])
    require(entry["id"] == RESOURCE and entry["file"] == RESOURCE+".json" and entry["visibility"] == "public"
            and entry["schema"] == replay["schema"] == SCHEMA and entry["snapshot"] == replay["snapshot"],
            "14B 归档身份不匹配")
    page = files["web/index.html"]
    main = re.search(rb'<script[^>]+src="\./(assets/[^"]+\.js)"', page)
    require(main is not None and "web/"+main[1].decode() in files, "网页主入口缺少构建文件")
    return files, entry, main[1].decode()


def system_value(service, field):
    return subprocess.check_output(["systemctl", "show", service, "--property", field, "--value"], text=True).strip()


def installed_paths(service):
    pid = int(system_value(service, "MainPID"))
    require(pid > 1, "中心服务尚未启动")
    work = Path(system_value(service, "WorkingDirectory")).resolve(strict=True)
    env = dict(row.split(b"=", 1) for row in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in row)
    dist = Path(os.fsdecode(env.get(b"AI2050_FRONTEND_DIST", work/"frontend/dist")))
    if not dist.is_absolute():
        dist = work/dist
    return work, dist.resolve(strict=True)


def safe_target(path):
    require(not path.is_symlink() and path.parent.resolve(strict=True) == path.parent
            and (not path.exists() or path.is_file()), f"目标不是可直接更新的常规文件：{path}")
    return path


def updates(files, entry, work, dist, *, check_space=True):
    root = work/"deploy/workspace_data"
    catalog = safe_target(root/"catalog.json")
    existing = json.loads(catalog.read_bytes())
    require(existing.get("schema") == "workspace_publication.v1", "已安装中心目录版本不兼容")
    entries = existing.setdefault("resources", [])
    found = [record for record in entries if record.get("id") == RESOURCE]
    require(found in ([], [entry]), "服务器已有同名异版归档，请检查中心目录")
    resource = safe_target(root/entry["file"])
    require(not resource.exists() or resource.read_bytes() == files["resource.json"], "服务器已有同名异版归档文件")
    changes = {resource: files["resource.json"]}
    for name, value in files.items():
        if name.startswith("web/assets/"):
            target = safe_target(dist/name.removeprefix("web/"))
            require(not target.exists() or target.read_bytes() == value, f"内容哈希资源冲突：{target.name}")
            changes[target] = value
    if not found:
        entries.append(entry)
        changes[catalog] = (json.dumps(existing, ensure_ascii=False, indent=2)+"\n").encode()
    for name in ("annotation.html", "index.html"):
        target = safe_target(dist/name)
        require(target.is_file(), f"已安装客户端缺少入口：{name}")
        changes[target] = files["web/"+name]
    pending = {path:value for path,value in changes.items() if not path.exists() or path.read_bytes() != value}
    if check_space:
        bytes_to_write = sum(len(value)+(path.stat().st_size if path.exists() else 0) for path,value in pending.items())
        for folder in (work, dist, root):
            require(shutil.disk_usage(folder).free >= bytes_to_write + 2**20, f"暂存和备份空间不足：{folder}")
    return pending


def replace(path, data):
    old = path.stat() if path.exists() else None
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".workbench-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            if old and hasattr(os, "chown"):
                os.chown(temporary, old.st_uid, old.st_gid)
            temporary.chmod(stat.S_IMODE(old.st_mode) if old else 0o644)
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def publish(work, changes, verify):
    if not changes:
        verify()
        return None
    backup = Path(tempfile.mkdtemp(prefix=".workbench-previous-", dir=work))
    originals = {}
    for index,path in enumerate(changes):
        saved = backup/f"{index:03d}-{path.name}" if path.exists() else None
        if saved:
            shutil.copy2(path, saved)
        originals[path] = saved
    (backup/"rollback.json").write_text(json.dumps({str(k):v.name if v else None for k,v in originals.items()},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"入口与目录备份：{backup}", flush=True)
    applied = []
    try:
        for path,value in changes.items():
            replace(path, value)
            applied.append(path)
        verify()
    except BaseException:
        for path in reversed(applied):
            previous = originals[path]
            if previous is None:
                path.unlink()
            else:
                replace(path, previous.read_bytes())
        print("验收中止，已恢复原入口和目录。", file=sys.stderr)
        raise
    return backup


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_center(base, path):
    with build_opener(NoRedirect()).open(base+path, timeout=12) as response:
        return response.read(8*2**20)


def confirm_goodfire(base):
    require(json.loads(read_center(base, "/api/health"))["service"] == "ai2050-center", "本机中心不健康")
    status = json.loads(read_center(base, "/api/goodfire-atlas/status"))
    require(status.get("available") is True and status["release"] == RELEASE, "需先启用已有 35B 图谱")


@contextmanager
def installation_lock(work):
    import fcntl

    with (work/".cross-layer-workbench.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description="检查或安装 AI2050 模型分析工作台更新")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--service", default="ai2050-center.service")
    parser.add_argument("--port", type=int, default=5010)
    args = parser.parse_args()
    require(re.fullmatch(r"[\w.-]+\.service", args.service) and 1 <= args.port <= 65535, "无效服务或端口")
    files, entry, main_asset = read_bundle(Path(sys.argv[0]))
    work, dist = installed_paths(args.service)
    base = f"http://127.0.0.1:{args.port}"
    confirm_goodfire(base)

    def verify():
        require(read_center(base, "/workbench") == files["web/index.html"], "网页入口读回失败")
        require(read_center(base, "/"+main_asset) == files["web/"+main_asset], "网页资源读回失败")
        actual = json.loads(read_center(base, "/api/research/workspace/resources/"+RESOURCE))
        require(actual == json.loads(files["resource.json"]), "14B 干预归档读回失败")
        require(json.loads(read_center(base, "/api/goodfire-atlas/cards/1049955"))["id"] == "L4_E1_N177__neg",
                "35B 深度卡读回失败")

    if args.check:
        plan = updates(files, entry, work, dist)
        print(f"预检通过。工作台目录：{dist}。待安装 {len(plan)} 个文件。")
    else:
        require(os.geteuid() == 0, "请通过 sudo 执行安装")
        with installation_lock(work):
            publish(work, updates(files, entry, work, dist), verify)
        print("安装并读回验证通过。刷新网页即可使用。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"工作台更新失败：{exc}") from None
