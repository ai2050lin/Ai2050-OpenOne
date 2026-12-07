"""Read existing, immutable MLP archives for the model scene."""
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Query
import numpy as np

from deploy.workspace_mlp_pack import NAMESPACE, validate as validate_display_manifest
from server import native_mlp_service as middle
from server import qwen14_mlp_service as late
from shared.dist_protocol.mechanism_trace import file_sha, unbits

RUNS = (
    (middle, middle.SPECS['qwen14']['run_id']),
    (late, late.RUN_V2),
)
STATISTICS = ('mean', 'std', 'min', 'max')


@lru_cache(maxsize=4)
def _archive_json(path, stamp):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=128)
def _revision(path, stamp):
    return file_sha(path)


class DisplayArchive:
    @staticmethod
    def folder(run):
        data = os.environ.get('AI2050_DIST_DIR')
        if not data:
            raise FileNotFoundError('Center data directory is unset')
        return Path(data).resolve() / NAMESPACE / run

    @classmethod
    def check(cls, block=None, unit=None, snapshot=None, run=None):
        try:
            path = cls.folder(run) / 'manifest.json'
            manifest = _archive_json(path, path.stat().st_mtime_ns)
            validate_display_manifest(manifest)
        except FileNotFoundError as exc:
            raise HTTPException(404, '3D 显示档案未安装。') from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(409, '3D 显示档案清单无效。') from exc
        if manifest['run_id'] != run or (snapshot and manifest['model_snapshot'] != snapshot):
            raise HTTPException(409, '3D 显示档案与模型快照或运行不匹配。')
        if block is not None and block not in manifest['blocks']:
            raise HTTPException(422, '此层未安装 3D 显示档案。')
        if unit is not None and not 0 <= unit < manifest['width']:
            raise HTTPException(422, '神经元编号越界。')
        return manifest

    @classmethod
    def path(cls, name, run):
        manifest = cls.check(run=run)
        record = next((item for item in manifest['files'] if item['path'] == name), None)
        base = cls.folder(run).resolve()
        path = (base / name).resolve()
        if record is None or path.parent != base or not path.is_file():
            raise HTTPException(404, '3D 显示档案缺少所读文件。')
        stamp = path.stat()
        if stamp.st_size != record['bytes'] or _revision(path, stamp.st_mtime_ns) != record['sha256']:
            raise HTTPException(409, '3D 显示档案文件校验失败。')
        return path

    tokenizer = staticmethod(middle.tokenizer)


def archive_revision(service, run):
    path = service.folder(run) / 'manifest.json'
    return _revision(path, path.stat().st_mtime_ns)


def catalog_entry(service, snapshot, run):
    try:
        meta = service.check(snapshot=snapshot, run=run)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        return None
    base = service.folder(run)
    files = {entry['path']: entry['bytes'] for entry in meta['files']}

    def present(name):
        path = base / name
        return path.is_file() and path.stat().st_size == files.get(name)

    if not all(present(name) for name in ('documents.json', 'tokenizer.json')):
        return None
    blocks = [block for block in meta['blocks'] if all(present(f'B{block}-{name}')
              for name in ('profile.json', 'cues.json', 'A.npy'))]
    if blocks:
        return {'run': run, 'revision': archive_revision(service, run), 'blocks': blocks, 'width': meta['width'],
                'package_format': meta['schema'], **({'source_revision': meta['source_revision']}
                if 'source_revision' in meta else {})}
    return None


def archive_catalog(snapshot):
    runs = []
    if snapshot == late.SNAPSHOT:
        for source, run in RUNS:
            entry = catalog_entry(source, snapshot, run) or catalog_entry(DisplayArchive, snapshot, run)
            if entry:
                runs.append(entry)
    return {'schema': 'workspace_mlp_atlas.v1', 'snapshot': snapshot, 'runs': runs}


def archive_block(snapshot, block, run, revision, unit=None):
    source = next((service for service, name in RUNS if run == name), None)
    if source is None or snapshot != late.SNAPSHOT:
        raise HTTPException(404, '此快照没有对应的 MLP 普查运行。')
    available = False
    for service in (source, DisplayArchive):
        try:
            current = archive_revision(service, run)
        except FileNotFoundError:
            continue
        available = True
        if current == revision:
            meta = service.check(block, unit, snapshot=snapshot, run=run)
            return service, {'snapshot': snapshot, 'run': run, 'revision': revision, 'block': block, 'width': meta['width']}
    if not available:
        raise HTTPException(404, '此运行的普查档案未安装。')
    raise HTTPException(409, '归档清单版本已变更，请同步目录。')


def read_archive(service, run, name):
    path = service.path(name, run)
    return _archive_json(path, path.stat().st_mtime_ns)


def profile_for(service, identity):
    profile = read_archive(service, identity['run'], f'B{identity["block"]}-profile.json')
    if any(profile.get(key) != identity[key] for key in ('block', 'width')) or profile.get('model_snapshot') != identity['snapshot']:
        raise HTTPException(409, '普查统计的模型快照、块或宽度不一致。')
    return profile


def document_at(documents, sample):
    positions = documents['positions']
    index, slot = divmod(sample, len(positions))
    return documents['docs'][index], index, slot, positions[slot]


def activation_matrix(service, identity, documents):
    path = service.path(f'B{identity["block"]}-A.npy', identity['run'])
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.shape != (len(documents['docs']), len(documents['positions']), identity['width']) or array.dtype != np.dtype('<u2'):
        raise HTTPException(409, '归档激活的形状或精度不一致。')
    return array


def include_routes(router, lookup_model, *, catalog_source=archive_catalog, block_source=archive_block):
    @router.get('/models/{snapshot}/mlp-atlas')
    def catalog(snapshot: str):
        lookup_model(snapshot)
        return catalog_source(snapshot)

    @router.get('/models/{snapshot}/mlp-atlas/{block}')
    def layer(snapshot: str, block: int, run: str, revision: str, metric: Literal['mean', 'std', 'min', 'max']='std'):
        lookup_model(snapshot)
        service, identity = block_source(snapshot, block, run, revision)
        profile = profile_for(service, identity)
        values = profile['fields']['A'][metric]
        if len(values) != identity['width'] or not np.isfinite(values).all():
            raise HTTPException(409, '普查统计包含缺值或宽度不匹配。')
        return {'schema': 'workspace_mlp_layer.v1', **identity, 'metric': metric, 'values': values}

    @router.get('/models/{snapshot}/mlp-atlas/{block}/units/{unit}')
    def unit_profile(snapshot: str, block: int, unit: int, run: str, revision: str):
        lookup_model(snapshot)
        service, identity = block_source(snapshot, block, run, revision, unit)
        profile = profile_for(service, identity)
        documents = read_archive(service, run, 'documents.json')
        cues = read_archive(service, run, f'B{block}-cues.json')['units']
        if len(cues) != identity['width'] or cues[unit]['unit'] != unit:
            raise HTTPException(409, '候选解释与神经元编号不一致。')
        path = service.path('tokenizer.json', run)
        tokenizer = service.tokenizer(str(path), path.stat().st_mtime_ns)
        activation = activation_matrix(service, identity, documents)
        poles = []
        for pole in ('positive', 'negative'):
            sample = profile['fields']['A']['holdout'][pole+'_indices'][unit][0]
            doc, index, slot, position = document_at(documents, sample)
            if doc['split'] != 'holdout':
                raise HTTPException(409, '两端上下文的留出划分不一致。')
            tokens = doc['tokens']
            poles.append({'pole': pole, 'sample': sample, 'document': doc['doc_id'], 'position': position,
                          'token_id': tokens[position], 'value': float(unbits(activation[index, slot, unit])),
                          'text': tokenizer.decode(tokens[max(0, position-31):position+1], skip_special_tokens=False)})
        fields = profile['fields']
        return {'schema': 'workspace_mlp_unit.v1', **identity, 'unit': unit, 'source_run': profile['run_id'],
                'stats': {field: {stat: fields[field][stat][unit] for stat in STATISTICS} for field in ('A', 'G', 'V')},
                'candidate': cues[unit], 'poles': poles, 'document_count': len(documents['docs']),
                'readouts_per_document': len(documents['positions']),
                'sign_regime_fractions': profile['sign_regime_fractions'][unit]}

    @router.get('/models/{snapshot}/mlp-atlas/{block}/field')
    def native_field(snapshot: str, block: int, run: str, revision: str, sample: int = Query(ge=0)):
        lookup_model(snapshot)
        service, identity = block_source(snapshot, block, run, revision)
        documents = read_archive(service, run, 'documents.json')
        if sample >= len(documents['docs']) * len(documents['positions']):
            raise HTTPException(422, '归档读出位置越界。')
        doc, index, slot, position = document_at(documents, sample)
        array = activation_matrix(service, identity, documents)
        values = unbits(array[index, slot]).tolist()
        if not np.isfinite(values).all():
            raise HTTPException(409, '归档激活包含无效读数。')
        return {'schema': 'workspace_mlp_field.v1', **identity, 'sample': sample, 'document': doc['doc_id'],
                'position': position, 'token_id': doc['tokens'][position], 'values': values}
