"""Read-only project status, derived from existing public sources."""
from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
from pathlib import Path
import time

from fastapi import APIRouter, Header, HTTPException, Response

from deploy import data_catalog_service, research_library
from server.rule_ledger_service import overview as ledger_overview
from shared.dist_protocol.mainline_state import MainlineStore


PREFIX = '/api/research/project-status'
router = APIRouter(prefix=PREFIX, tags=['project-status'])
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def standard():
    path = Path(__file__).resolve().parents[1] / 'shared/dist_protocol/project_standard.json'
    return json.loads(path.read_text(encoding='utf-8'))


def mainline():
    state = MainlineStore(research_library.library()).stored()
    if state is None:
        return None
    view = state['view']
    revision = MainlineStore.envelope(state)['revision']
    scores = [data_catalog_service.fields(row, 'name', 'value', 'desc') for row in view['SCORES']]
    return {'revision': revision, 'sequence': state['sequence'], 'updated_at': state.get('updated_at'),
            'model_snapshot': state['model_snapshot'],
            'branch': data_catalog_service.fields(state['active_branch'], 'id', 'phase', 'status', 'summary'),
            'scores': scores,
            'milestones': [{'id': row['id'], 'title': row['name'], 'completed': len(row['done']),
                            'planned': len(row['gates'])} for row in view['STAGES']]}


def execution_counts(db, *, linked=False):
    where = 'WHERE k.work_unit_id IS NOT NULL' if linked else ''
    now = time.time()
    row = db.execute(f'''SELECT COUNT(*) AS total,
        COUNT(CASE WHEN k.status='queued' THEN 1 END) AS queued,
        COUNT(CASE WHEN k.status='claimed' AND k.lease_until>=? THEN 1 END) AS running,
        COUNT(CASE WHEN k.status='done' THEN 1 END) AS completed,
        COUNT(CASE WHEN k.status='failed' THEN 1 END) AS failed,
        COUNT(CASE WHEN COALESCE(k.result_sha,'')<>'' THEN 1 END) AS uploaded,
        COUNT(CASE WHEN COALESCE(k.result_sha,'')<>'' AND a.status IS NULL THEN 1 END) AS awaiting_audit,
        MIN(CASE WHEN a.status IS NULL AND r.uploaded_at > 0 AND r.uploaded_at <= ? THEN r.uploaded_at END) AS oldest_upload,
        COUNT(CASE WHEN COALESCE(k.result_sha,'')<>'' AND a.status IS NULL AND
            (r.uploaded_at IS NULL OR r.uploaded_at <= 0 OR r.uploaded_at > ?) THEN 1 END) AS undated
        FROM tasks k LEFT JOIN audits a ON a.result_sha=k.result_sha
        LEFT JOIN results r ON r.sha=k.result_sha {where}''', (now, now, now)).fetchone()
    counts = dict(row)
    oldest = counts.pop('oldest_upload')
    counts['audit_wait'] = {'oldest_known_seconds': int(now - oldest) if oldest is not None else None,
                            'undated_tasks': counts.pop('undated')}
    return {'scope': 'linked_work_units' if linked else 'public_templates', **counts}


def execution():
    return execution_counts(research_library.services().public_db())


@router.get('/execution')
def private_execution(response: Response, authorization: str = Header(''), x_admin_token: str = Header('')):
    center = research_library.services()
    if not center._admin_reader(x_admin_token, authorization):
        raise HTTPException(403, '查看已关联的研究工作单元需要管理员权限。')
    response.headers['Cache-Control'] = 'private, no-store'
    response.headers['Vary'] = 'Authorization, X-Admin-Token'
    work = center.research_work_units(language_graph_target_id='', offset=0, limit=1,
                                      authorization=authorization, x_admin_token=x_admin_token)
    counts = work['counts']
    return {'schema': 'project_execution.v1', **execution_counts(center._db(), linked=True),
            'runnable_contracts': counts['runnable_contracts'], 'invalid_runnable_contracts': counts['invalid_runnable_contracts']}


def nodes():
    center = research_library.services()
    row = center.public_db().execute('SELECT COUNT(*) AS registered, '
        'COUNT(CASE WHEN last_seen>=? THEN 1 END) AS online FROM nodes',
        (time.time() - center.NODE_ONLINE_WINDOW,)).fetchone()
    return dict(row)


def evidence():
    doc = research_library.overview()
    return {'published_artifacts': doc['artifacts'], 'feature_revisions': doc['graph_revisions']['feature'],
            'edge_revisions': doc['graph_revisions']['edge']}


def rules():
    ledger = ledger_overview()
    if not ledger['available']:
        return None
    return {'updated_at': ledger['updated_at'], 'states': ledger['counts']['by_status'],
            'retest_blocked': ledger['counts']['blocked']}


def goodfire():
    counts, rows = data_catalog_service.goodfire_mlp()
    return {**counts, 'workbench': [data_catalog_service.fields(row, 'model', 'model_snapshot', 'run',
        'blocks', 'width', 'revision', 'package_format') for row in rows if row['surface'] == 'workspace']}


SOURCES = {
    'mainline': ('/api/research/mainline', mainline),
    'execution': ('/api/tasks', execution),
    'nodes': ('/api/distributed/summary', nodes),
    'evidence': ('/api/research-library/overview', evidence),
    'rules': ('/api/rules/overview', rules),
    'goodfire': ('/api/research/data-catalog?type=goodfire_mlp', goodfire),
    'packs': ('/api/research/data-catalog?type=datapacks', lambda: data_catalog_service.datapacks()[0]),
    'language': ('/api/research/data-catalog?type=language', lambda: data_catalog_service.language()[0]),
}


@router.get('')
def status(response: Response):
    import platform_service as platform

    response.headers['Cache-Control'] = 'no-store'
    sources = {}
    for key, (href, read) in SOURCES.items():
        try:
            value = read()
            state = 'pending' if value is None else 'partial' if None in value.values() else 'ready'
        except Exception as exc:
            log.warning('Project status source %s unavailable (%s)', key, type(exc).__name__)
            value, state = None, 'unavailable'
        sources[key] = {'state': state, 'source': href, 'value': value}
    return {'schema': 'project_status.v1', 'checked_at': datetime.now(timezone.utc).isoformat(),
            'center_version': platform.PLATFORM_VERSION, 'standard_revision': standard()['revision'],
            'standard_url': PREFIX + '/standard', 'sources': sources}


router.add_api_route('/standard', standard, methods=['GET'])
