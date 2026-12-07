"""Enable the verified public Goodfire atlas on the installed centre application."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from urllib.request import build_opener, HTTPRedirectHandler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.center_data_rebuild import file_hash, health, require, systemctl, write
from deploy.goodfire_35b_pack import DB_SHA, MANIFEST_SHA, RELEASE
from deploy.storage_policy import check_write

ANCHOR = ("    from server.native_mlp_service import router as native_mlp_router\n"
          "    app.include_router(native_mlp_router)\n")
ROUTE = ("    if os.environ.get('AI2050_GOODFIRE_DATA_DIR'):\n"
         "        from server.goodfire_public_atlas import router as goodfire_public_router\n"
         "        app.include_router(goodfire_public_router)\n")
PAYLOAD = ("server/goodfire_public_atlas.py", "tools/import_goodfire_atlas.py")


def patch_app(raw):
    source = raw.decode("utf-8")
    lf_count = source.count(ANCHOR)
    crlf_anchor = ANCHOR.replace("\n", "\r\n")
    require(lf_count + source.count(crlf_anchor) == 1,
            "Installed centre entrypoint differs; use the standard release instead")
    anchor = ANCHOR if lf_count else crlf_anchor
    route = ROUTE if lf_count else ROUTE.replace("\n", "\r\n")
    if route in source:
        return raw
    require("goodfire_public_router" not in source, "Installed centre has a different Goodfire registration")
    modified = source.replace(anchor, anchor + route)
    compile(modified, "deploy/center_app.py", "exec")
    return modified.encode()


def replace(path, value):
    require(not path.is_symlink(), f"Refusing symbolic link {path}")
    old = path.stat() if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + f".goodfire-{os.getpid()}")
    stream = partial.open("xb")
    try:
        with stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if old is not None:
            os.chown(partial, old.st_uid, old.st_gid)
            partial.chmod(stat.S_IMODE(old.st_mode))
        else:
            partial.chmod(0o644)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def confirm(at):
    opener = build_opener(NoRedirect())
    health(at + "/api/health")
    with opener.open(at + "/api/goodfire-atlas/status", timeout=15) as response:
        result = json.load(response)
    require(result.get("available") is True and result["release"] == RELEASE, "35B status failed after activation")
    with opener.open(at + "/api/goodfire-atlas/cards/1049955", timeout=25) as response:
        require(json.load(response)["id"] == "L4_E1_N177__neg", "Deep-card verification failed")


def stage_web(payload, app, service, tag):
    root = payload / "web-client"
    require((root / "index.html").is_file(), "Missing bundled web index")
    pid = int(systemctl("show", service, "--property=MainPID", "--value"))
    configured = [v.split(b"=",1)[1].decode() for v in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                  if v.startswith(b"AI2050_FRONTEND_DIST=")]
    dist = Path(configured[0]) if configured else app / "frontend/dist"
    require(dist.is_absolute() and dist.resolve(strict=True) == dist and dist.is_dir(),
            "Resolve the actual installed frontend directory first")
    incoming = list(p for p in root.rglob("*") if p.is_file())
    require(all(not p.is_symlink() and (p.relative_to(root).parts[0] == "assets"
                or (p.parent == root and p.suffix == ".html")) for p in incoming),
            "The web payload must contain only built assets and entry pages")
    accepted = [p for p in dist.rglob("*") if p.is_file()]
    require(not any(p.is_symlink() for p in dist.rglob("*")), "An installed frontend symlink needs manual review")
    stage = check_write(dist.with_name(dist.name+f".goodfire-{tag}.staging"),
                        sum(p.stat().st_size for p in [*incoming,*accepted]), operation="部署 Goodfire 客户端")
    prior = dist.with_name(dist.name+f".goodfire-{tag}.previous")
    require(not stage.exists() and not prior.exists(), "Frontend staging from an earlier attempt already exists")
    shutil.copytree(dist,stage)
    for p in incoming:
        f = stage / p.relative_to(root)
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p,f)
    return dist, stage, prior


def activate(args):
    require(re.fullmatch(r"[A-Za-z0-9_.-]+\.service", args.service), "Use an explicit systemd service name")
    require(re.fullmatch(r"http://127\.0\.0\.1:\d+", args.local_url), "Use the actual localhost centre port")
    app = Path(systemctl("show", args.service, "--property=WorkingDirectory", "--value")).resolve(strict=True)
    data = args.atlas_dir.resolve(strict=True)
    require(re.fullmatch(r"/[A-Za-z0-9_./-]+", str(data)) and data.name == RELEASE, "Use an absolute atlas path without spaces")
    require(file_hash(data/"manifest.json") == MANIFEST_SHA and file_hash(data/"atlas.sqlite") == DB_SHA,
            "Run the pinned atlas pack installer first")
    require((data/"raw/label_atlas_data/map/overview.bin").is_file(), "Installed atlas map is missing")
    payload = args.payload.resolve(strict=True)
    entrypoint = app/"deploy/center_app.py"
    routes = patch_app(entrypoint.read_bytes())
    for name in PAYLOAD:
        source = payload/name
        require(not source.is_symlink() and source.resolve(strict=True).is_relative_to(payload), "Unsafe payload path")
        compile(source.read_bytes(), name, "exec")
    drop = Path("/etc/systemd/system")/(args.service + ".d")/"35b-goodfire.conf"
    files = {app/name:(payload/name).read_bytes() for name in PAYLOAD}
    files[entrypoint] = routes
    files[drop] = f"[Service]\nEnvironment=AI2050_GOODFIRE_DATA_DIR={data}\n".encode()
    for path in files:
        require(not path.is_symlink() and path.parent.resolve() == path.parent, f"Unsafe target {path}")
    backup = args.backup_dir.resolve()
    backup.mkdir(parents=False, mode=0o700)
    originals = {}
    paths = {}
    for n, path in enumerate(files):
        content = path.read_bytes() if path.exists() else None
        originals[path] = content
        if content is not None:
            member = f"{n:02d}-{path.name}"
            (backup/member).write_bytes(content)
            paths[str(path)] = {"path": member, "sha256": hashlib.sha256(content).hexdigest()}
        else:
            paths[str(path)] = None
    write(backup/"rollback.json", paths)
    web = stage_web(payload,app,args.service,backup.name) if args.install_web else None
    web_moved = False
    applied = []
    try:
        for path, value in files.items():
            replace(path,value)
            applied.append(path)
        if web:
            dist, stage, prior = web
            dist.rename(prior)
            web_moved = True
            stage.rename(dist)
        systemctl("daemon-reload")
        systemctl("restart",args.service)
        confirm(args.local_url)
    except BaseException:
        if web_moved:
            if dist.exists():
                dist.rename(stage)
            prior.rename(dist)
        for path in reversed(applied):
            if originals[path] is None:
                path.unlink()
            else:
                replace(path,originals[path])
        systemctl("daemon-reload")
        systemctl("restart",args.service)
        raise
    print(f"35B status and card passed; previous files: {backup}", flush=True)
    if web:
        print(f"Previous web directory: {prior}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--atlas-dir", required=True, type=Path)
    cli.add_argument("--payload", required=True, type=Path)
    cli.add_argument("--backup-dir", required=True, type=Path)
    cli.add_argument("--service", default="ai2050-center.service")
    cli.add_argument("--local-url", default="http://127.0.0.1:5010")
    cli.add_argument("--install-web", action="store_true", help="also publish the bundled client assets")
    try:
        activate(cli.parse_args())
    except (ValueError, OSError, SyntaxError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from None
