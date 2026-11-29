"""Serve the verified Qwen3-14B atlas and Model Analysis on local loopback."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.qwen14_mlp_service import SNAPSHOT, WIDTH, tokenizer
from server.workspace_mlp_atlas import include_routes
from shared.dist_protocol.mechanism_trace import file_sha

DATA = ROOT / 'tests/gpt5/result/qwen14_goodfire_early_v2'
TOKENIZER = ROOT / 'models/hf/Qwen3-14B/tokenizer.json'


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=48)
def checked_sha(path, size, mtime):
    return file_sha(path)


class LocalAtlas:
    def __init__(self):
        index_path = DATA / 'atlas-index.json'
        index = read(index_path)
        if (index['model_snapshot'] != SNAPSHOT or index['native_units'] != 40 * WIDTH or
                [row['block'] for row in index['blocks']] != list(range(40))):
            raise ValueError('The local atlas does not cover the expected model and blocks')
        files = {ROOT / row['path']: row for row in index['archive_files']}
        self.files = {}
        self.blocks = {}
        self.revision = file_sha(index_path)
        plan = read(DATA/'plan.json')
        tokenizer_sha = plan['acquisition']['tokenizer_sha256']
        token_ref = {'bytes': TOKENIZER.stat().st_size, 'sha256': tokenizer_sha}
        manifests = {}
        for row in index['blocks']:
            block, run = row['block'], row['run_id']
            profile_path = ROOT / row['files']['profile']['path']
            folder = profile_path.parent
            if folder not in manifests:
                if run == index['run_id']:
                    questions = folder / 'questions.jsonl'
                    docs = folder / 'documents.json'
                    saved = read(docs)
                    if (file_sha(questions) != plan['dataset']['questions_file_sha256'] or
                            saved['docs'] != [json.loads(line) for line in questions.read_bytes().splitlines()] or
                            saved['positions'] != plan['acquisition']['capture']['readouts']):
                        raise ValueError('The early atlas documents differ from the frozen inputs')
                    files[docs] = {'bytes': docs.stat().st_size, 'sha256': file_sha(docs)}
                    manifests[folder] = files
                else:
                    meta = read(folder / 'manifest.json')
                    if meta['model_snapshot'] != SNAPSHOT:
                        raise ValueError('An archive manifest has a different model snapshot')
                    manifests[folder] = {folder / item['path']: item for item in meta['files']}
            manifest = manifests[folder]
            docs = folder / 'documents.json'
            entries = self.files.setdefault(run, {'tokenizer.json': (TOKENIZER, token_ref),
                                                 docs.name: (docs, manifest[docs])})
            self.blocks.setdefault(run, []).append(block)
            for field in ('profile', 'candidate_contexts', 'A'):
                ref = row['files'][field]
                path = ROOT / ref['path']
                if path.parent != folder:
                    raise ValueError('An atlas artifact is outside its source directory')
                entries[path.name] = (path, ref if 'sha256' in ref else manifest[path])

    tokenizer = staticmethod(tokenizer)

    def path(self, name, run):
        entry = self.files.get(run, {}).get(name)
        if not entry:
            raise HTTPException(404, '本机档案未登记该文件')
        path, ref = entry
        try:
            stat = path.stat()
        except FileNotFoundError as error:
            raise HTTPException(404, '本机档案文件已移动或缺失') from error
        if stat.st_size != ref['bytes'] or checked_sha(path, stat.st_size, stat.st_mtime_ns) != ref['sha256']:
            raise HTTPException(409, '本机档案文件校验失败')
        return path

    def catalog(self, snapshot):
        return {'schema': 'workspace_mlp_atlas.v1', 'snapshot': snapshot,
                'runs': [{'run': run, 'revision': self.revision, 'width': WIDTH, 'blocks': blocks}
                         for run, blocks in self.blocks.items()]}

    def block(self, snapshot, block, run, revision, unit=None):
        if block not in self.blocks.get(run, []):
            raise HTTPException(404, '此块不在所选本机档案')
        if revision != self.revision:
            raise HTTPException(409, '本机档案已更新，请同步目录')
        if unit is not None and not 0 <= unit < WIDTH:
            raise HTTPException(422, '单元超出模型范围')
        return self, {'snapshot': snapshot, 'run': run, 'revision': revision, 'block': block, 'width': WIDTH}


def build_app(dist):
    atlas = LocalAtlas()
    model = next(row for row in read(ROOT/'deploy/workspace_data/catalog.json')['models']
                 if row['model_snapshot'] == SNAPSHOT)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])
    workspace = APIRouter(prefix='/api/research/workspace')

    @app.get('/api/platform/config')
    def platform_config():
        return {'schema': 'platform_config.v1', 'title': '本机 Qwen3-14B 神经元档案',
                'local_mlp_atlas': True, 'task_kinds': [], 'local_tools': False}

    def lookup(snapshot):
        if snapshot != SNAPSHOT:
            raise HTTPException(404, '此本机视图仅包含 Qwen3-14B 的已核验快照')
        return model

    @workspace.get('/catalog')
    def catalog():
        return {'schema': 'workspace_catalog.v1', 'models': [model], 'archives': [], 'resources': []}

    include_routes(workspace, lookup, catalog_source=atlas.catalog, block_source=atlas.block)
    app.include_router(workspace)
    app.mount('/', StaticFiles(directory=dist, html=True))
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist', type=Path, default=ROOT/'frontend/dist')
    parser.add_argument('--port', type=int, default=5099)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(build_app(args.dist.resolve(strict=True)), host='127.0.0.1', port=args.port)
