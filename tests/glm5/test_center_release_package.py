# -*- coding: utf-8 -*-
"""发布包自检：把 scripts/build_center_release.py 的清单（或打好的 tar.gz）放进隔离目录，验证
(1) 包内模块引用闭合、(2) 中心能从隔离目录启动并回答健康检查与关键读接口。

2026-11-28 的 1.0.49 事故：workspace_service.py 顶部无条件引用的 workspace_color_replay.py /
workspace_study_replay.py 不在打包清单里。本机既有测试全部通过——它们用的是仓库目录——到服务器上启动即
ModuleNotFoundError，升级脚本自动回退。此后：改清单或新增 deploy / server 模块后必须跑本文件；
打包脚本本身也会在打包前做同一项引用闭合检查。

用法：
    python tests/glm5/test_center_release_package.py -v                        # 检查仓库里的清单
    set AI2050_RELEASE_PKG=D:\\...\\ai2050-center-1.0.50.tar.gz && python ...   # 检查打好的发布包

不加载模型、不访问外网、不占用端口：中心在进程内用 TestClient 启动（会触发 startup / shutdown）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 参与层测试会把仓库的 deploy/ 放进 sys.path；本文件必须让隔离目录排在最前，否则测的是仓库而不是发布包。
for _p in (str(ROOT / 'deploy'), str(ROOT)):
    while _p in sys.path:
        sys.path.remove(_p)


def _load_builder():
    spec = importlib.util.spec_from_file_location('_build_center_release', ROOT / 'scripts' / 'build_center_release.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BUILDER = _load_builder()
TOPS = BUILDER.PACKAGED_PACKAGES


def _staging_root() -> Path:
    temp = ROOT / 'tests' / 'glm5_temp'
    return Path(tempfile.mkdtemp(prefix='pkg_', dir=str(temp) if temp.is_dir() else None))


def stage_from_manifest() -> Path:
    staging = _staging_root()
    for src in BUILDER.files():
        dst = staging / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return staging


def stage_from_package(pkg: Path) -> Path:
    staging = _staging_root()
    with tarfile.open(pkg, 'r:gz') as tar:
        members = tar.getmembers()
        tops = {m.name.split('/', 1)[0] for m in members}
        if len(tops) != 1:
            raise AssertionError(f'发布包应只有一个顶层目录，实际：{sorted(tops)}')
        for m in members:
            parts = Path(m.name).parts[1:]
            if not parts:
                continue
            target = staging.joinpath(*parts)
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    return staging


def discard(staging: Path) -> bool:
    """清理隔离目录。宿主的安全删除层可能把整目录删除改道到回收站并失败，所以逐文件再来一遍；
    仍失败就如实报告路径（每次运行约 63 MB，不能悄悄留下）。"""
    shutil.rmtree(staging, ignore_errors=True)
    for path in sorted(staging.rglob('*'), key=lambda p: len(p.parts), reverse=True) if staging.exists() else ():
        try:
            path.rmdir() if path.is_dir() and not path.is_symlink() else path.unlink()
        except OSError:
            pass
    try:
        staging.rmdir()
    except OSError:
        pass
    return not staging.exists()


STAGING = stage_from_package(Path(os.environ['AI2050_RELEASE_PKG'])) if os.environ.get('AI2050_RELEASE_PKG') \
    else stage_from_manifest()


def closure(paths=None) -> tuple[list[str], set[str]]:
    return BUILDER.import_closure([p for p in STAGING.rglob('*') if p.is_file()] if paths is None else paths,
                                  STAGING, ROOT)


def close_sqlite() -> None:
    """关掉本进程里所有 SQLite 连接。Windows 下文件句柄不释放，隔离目录就无法清理；
    中心各服务把连接存在 thread-local 和模块变量里，没有统一的关闭入口，只能按对象找。"""
    import gc
    import sqlite3
    for obj in gc.get_objects():
        if isinstance(obj, sqlite3.Connection):
            try:
                obj.close()
            except sqlite3.Error:
                pass


class CenterReleasePackageTest(unittest.TestCase):
    def test_01_import_closure(self) -> None:
        missing, _ = closure()
        self.assertEqual(missing, [], '\n包内模块引用了不随包的文件：\n  ' + '\n  '.join(missing))

    def test_01b_intentional_list_is_current(self) -> None:
        """有意不随包的每一条都必须仍被包内代码引用：模块进了包或引用被删，就把条目一并删掉。"""
        _, intentional = closure()
        self.assertEqual(intentional, set(BUILDER.INTENTIONAL_NOT_SHIPPED),
                         'INTENTIONAL_NOT_SHIPPED 与实际不符——多了：%s；少了：%s'
                         % (sorted(set(BUILDER.INTENTIONAL_NOT_SHIPPED) - intentional),
                            sorted(intentional - set(BUILDER.INTENTIONAL_NOT_SHIPPED))))

    def test_01c_closure_catches_a_dropped_module(self) -> None:
        """反向用例：把 1.0.49 漏掉的那个模块从清单里拿掉，检查必须报出来。"""
        kept = [p for p in STAGING.rglob('*') if p.is_file() and p.name != 'workspace_color_replay.py']
        missing, _ = closure(kept)
        self.assertEqual(len(missing), 1, missing)
        self.assertIn('deploy.workspace_color_replay', missing[0])
        self.assertIn('deploy/workspace_service.py', missing[0])

    def test_02_center_boots_from_staging(self) -> None:
        for name in [n for n in sys.modules if n.split('.', 1)[0] in TOPS]:
            del sys.modules[name]                    # 清掉仓库版本，保证测的是隔离目录
        env = {
            'AI2050_DIST_DIR': str(STAGING / '_data'),
            'AI2050_SNAPSHOT_DISABLE': '1',          # 快照后台线程与本次无关
            'AI2050_GOODFIRE_DATA_DIR': str(STAGING / '_goodfire'),
        }
        cleared = ('AI2050_PLATFORM_CONFIG', 'AI2050_LOCAL_TOOLS', 'AI2050_DIST_ADMIN_TOKEN', 'AI2050_NATIVE_DIR',
                   'AI2050_FLEET_DB', 'AI2050_FLEET_DIST_DB', 'AI2050_FLEET_EXTERNAL_PARTICIPATION',
                   'AI2050_FLEET_TRUSTED_NODES')
        saved = {k: os.environ.get(k) for k in (*env, *cleared)}
        os.environ.update(env)
        for k in cleared:
            os.environ.pop(k, None)
        cwd = os.getcwd()
        os.chdir(STAGING)
        sys.path.insert(0, str(STAGING))
        try:
            from fastapi.testclient import TestClient
            import deploy.center_app as center
            self.assertEqual(Path(center.__file__).resolve().parent, (STAGING / 'deploy').resolve(),
                             '测到了仓库目录而不是隔离目录')
            app = center.create_app()
            want = (STAGING / 'VERSION').read_text(encoding='utf-8').strip()
            with TestClient(app) as client:
                health = client.get('/api/health')
                self.assertEqual(health.status_code, 200, health.text)
                self.assertEqual(health.json().get('version'), want, health.text)
                goodfire = client.get('/api/goodfire-atlas/status')
                self.assertEqual(goodfire.status_code, 200, goodfire.text)
                self.assertEqual(goodfire.json()['schema'], 'goodfire_public_atlas.v1')
                self.assertIs(goodfire.json()['available'], False)
                for path in ('/live', '/join.md', '/api/fleet/state', '/api/fleet/events', '/api/platform/config',
                             '/api/research/workspace/catalog'):     # 1.0.49 事故模块的读接口：空数据目录也要能答
                    got = client.get(path)
                    self.assertEqual(got.status_code, 200, f'{path} → {got.status_code} {got.text[:200]}')
                live = client.get('/api/fleet/live/state').json()
                self.assertEqual(live['schema'], 'fleet_live.v1')
                self.assertIs(live['external_participation'], False)
                self.assertEqual(live['tasks'], [])
                self.assertIs(client.get('/api/fleet/state').json()['external_participation'], False)
                self.assertEqual(client.get('/api/fleet/live/review').status_code, 401)
                self.assertEqual(client.get('/api/fleet/heldout').status_code, 401)
                manifest = json.loads((STAGING / 'RELEASE_MANIFEST.json').read_bytes()) if (
                    STAGING / 'RELEASE_MANIFEST.json').is_file() else {}
                expected = manifest.get('required_runnable_contracts')
                if expected:
                    units = client.get('/api/research/work-units')
                    self.assertEqual(units.status_code, 200, units.text)
                    ready = {r['contract_id']: r['contract_sha256'] for r in units.json()['runnable_contracts']}
                    self.assertEqual({cid: ready.get(cid) for cid in expected}, expected)
                    self.assertEqual(units.json()['work_units'], [])
                    self.assertEqual(client.get('/api/platform/datapack').status_code, 404)
        finally:
            close_sqlite()
            os.chdir(cwd)
            sys.path.remove(str(STAGING))
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        if not discard(STAGING):
            sys.stderr.write(f'\n[test_center_release_package] 未能清理隔离目录（约 63 MB），请手动删除：{STAGING}\n')
