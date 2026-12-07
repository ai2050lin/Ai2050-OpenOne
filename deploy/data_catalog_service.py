"""Read-only discovery for existing public center data and versioned format contracts."""
from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query, Response

from deploy import research_library, test_record_catalog, workspace_service
from server import native_mlp_service, neuron_census_service, qwen14_mlp_service, workspace_mlp_atlas


PREFIX = '/api/research/data-catalog'
WORKSPACE = '/api/research/workspace'
router = APIRouter(prefix=PREFIX, tags=['data-catalog'])
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def registry():
    return json.loads(Path(__file__).with_name('data_catalog_formats.json').read_text(encoding='utf-8'))


def fields(row, *names):
    return {key: row[key] for key in names if key in row}


def workspace():
    doc = workspace_service.catalog_data()
    models = [{**fields(row, 'model_snapshot', 'model', 'n_layers', 'n_heads', 'd_ff'), 'kind': 'model',
               'structure_available': row['capabilities']['structure'],
               'href': f"{WORKSPACE}/models/{row['model_snapshot']}/architecture" if row['capabilities']['structure']
                       else f'{WORKSPACE}/catalog'} for row in doc['models']]
    archives = [{**fields(row, 'id', 'run', 'snapshot', 'title', 'revision'), 'kind': 'archive',
                 'href': f"{WORKSPACE}/archives/{row['id']}"} for row in doc['archives']]
    return {'models': len(models), 'archives': len(archives), 'resources': len(doc['resources'])}, models + archives


def goodfire_mlp():
    visible = {row['model_snapshot']: row['model'] for row in workspace_service.models()}
    rows = []
    for snapshot, model in visible.items():
        href = f'{WORKSPACE}/models/{snapshot}/mlp-atlas'
        for entry in workspace_mlp_atlas.archive_catalog(snapshot)['runs']:
            rows.append({**entry, 'model_snapshot': snapshot, 'model': model, 'surface': 'workspace', 'href': href})
    native = [(native_mlp_service, spec['snapshot'], spec['run_id'], '/api/research/native-mlp?' + urlencode({'model': key}))
              for key, spec in native_mlp_service.SPECS.items()]
    native += [(qwen14_mlp_service, qwen14_mlp_service.SNAPSHOT, run, '/api/research/qwen14-mlp?' + urlencode({'run': run}))
               for run in (qwen14_mlp_service.RUN, qwen14_mlp_service.RUN_V2)]
    workspace_count = len(rows)
    for service, snapshot, run, href in native:
        if snapshot not in visible:
            continue
        entry = workspace_mlp_atlas.catalog_entry(service, snapshot, run)
        if entry:
            rows.append({**entry, 'model_snapshot': snapshot, 'model': visible[snapshot], 'surface': 'full_native', 'href': href})
    return {'workspace_runs': workspace_count, 'native_runs': len(rows) - workspace_count}, rows


def test_records():
    rows = test_record_catalog.document('goodfire')['records']
    return {'records': len(rows)}, [fields(row, 'id', 'title', 'status', 'group') for row in rows]


def research():
    summary = research_library.overview()
    catalog = research_library.catalog()
    rows = [fields(row, 'sha', 'model', 'kind', 'created', 'bytes') for row in summary['recent']]
    return {'artifacts': summary['artifacts'],
            'feature_revisions': summary['graph_revisions']['feature'],
            'edge_revisions': summary['graph_revisions']['edge'],
            'registered_datasets': len(catalog['datasets']), 'registered_claims': len(catalog['claims'])}, rows


def distributed():
    summary = research_library.services().distributed_summary()
    rows = [fields(row, 'tm_id', 'name', 'dim', 'status', 'results') for row in summary['templates']]
    return {'templates': len(rows), 'results': summary['results_total']}, rows


def census():
    doc = neuron_census_service.index()
    return {'census_runs': len(doc['census']), 'selectivity_runs': len(doc['selectivity'])}, [
        fields(row, 'run', 'model_key', 'n_tokens', 'n_layers', 'd_ff') for row in doc['census']]


def language():
    import platform_service as platform
    from deploy.lang_map_service import map_ep

    mapping = map_ep()
    atlas = platform._lang_atlas()
    tree_items = len(atlas['data']['tree']['items']) if atlas else None
    stats = fields(mapping['stats'], 'domains', 'items', 'words')
    return {**stats, 'tree_items': tree_items}, []


def benchmark():
    import platform_service as platform

    doc = platform.lang_datasets_ep()
    if not doc['available']:
        if doc.get('reason'):
            raise ValueError('Benchmark metadata unavailable')
        return {'datasets': 0}, []
    mode = doc['source']['mode']
    rows = [{**fields(row, 'id', 'label', 'n_questions'), 'source_mode': mode} for row in doc['datasets']]
    return {'datasets': len(rows), 'index_questions': doc['source']['n_questions']}, rows


def datapacks():
    import datapack as dp

    center = research_library.services()
    scope = center.public_cache_scope()
    data_dir = center._DATA_DIR
    main = dp.read_meta(data_dir, scope=scope)
    main_available = bool(main) and (dp.pack_dir(data_dir, scope=scope) / 'datapack.json.gz').is_file()
    extras = [row for row in dp.extras_meta(data_dir, scope=scope)
              if dp.extra_file(data_dir, row['id'], scope=scope).is_file()]
    if center.public_cache_scope() != scope:
        raise ValueError('Public scope changed while listing packs')
    rows = [{'id': 'main', **fields(main, 'version', 'n_entries', 'bytes', 'created_at')}] if main_available else []
    rows += [fields(row, 'id', 'kind', 'version', 'n_entries', 'bytes', 'created_at') for row in extras]
    return {'main_packs': int(main_available), 'extra_packs': len(extras)}, rows


PROVIDERS = {'workspace': workspace, 'goodfire_mlp': goodfire_mlp, 'goodfire_records': test_records,
             'research': research, 'distributed': distributed, 'census': census,
             'language': language, 'benchmark': benchmark, 'datapacks': datapacks}


@router.get('')
def catalog(response: Response, data_type: str | None = Query(None, alias='type'), limit: int = Query(10, ge=0, le=100)):
    response.headers['Cache-Control'] = 'no-store'
    specs = registry()['types']
    if data_type is not None and data_type not in specs:
        raise HTTPException(404, '未知的数据类型。')
    selected = (data_type,) if data_type is not None else specs
    sections = []
    for key in selected:
        spec = specs[key]
        info = {'type': key, **fields(spec, 'title', 'access', 'links'), 'format_ids': spec['formats']}
        if spec['access'] == 'admin':
            sections.append({**info, 'state': 'restricted', 'counts': None, 'items': []})
            continue
        try:
            counts, items = PROVIDERS[key]()
        except Exception as exc:
            log.warning('Data catalog source %s unavailable (%s)', key, type(exc).__name__)
            sections.append({**info, 'state': 'unavailable', 'counts': None, 'items': []})
            continue
        state = 'partial' if None in counts.values() else 'available' if any(counts.values()) else 'empty'
        sections.append({**info, 'state': state, 'counts': counts, 'items': items[:limit],
                         'has_more_items': len(items) > limit or (key == 'research' and counts['artifacts'] > len(items))})
    return {'schema': 'center_data_catalog.v1', 'observed_at': datetime.now(timezone.utc).isoformat(),
            'scope': 'public', 'types': sections, 'formats_url': PREFIX + '/formats'}


@router.get('/formats')
def formats():
    return {'schema': 'center_data_formats.v1', 'formats': [
        {'id': key, 'title': spec['title'], 'href': f'{PREFIX}/formats/{key}'}
        for key, spec in registry()['formats'].items()]}


@router.get('/formats/{format_id}')
def format_detail(format_id: str):
    spec = registry()['formats'].get(format_id)
    if spec is None:
        raise HTTPException(404, '未知的数据格式版本。')
    return {'schema': 'center_data_format.v1', 'id': format_id, **spec}
