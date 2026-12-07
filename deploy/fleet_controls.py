"""Schema and approval validation for fleet participation and public snapshots."""
from __future__ import annotations

import hashlib
import math
import statistics
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TASK_ROLES = {'analyst': frozenset({'analysis', 'interpretation'}),
              'redteam': frozenset({'redteam'}), 'planner': frozenset(), 'observer': frozenset()}
RATES = {'redeem': (6, 60), 'seats': (8, 60), 'claim': (24, 60), 'submit': (20, 60)}

SCHEMA = """
CREATE TABLE IF NOT EXISTS fleet_invites(
    invite_id TEXT PRIMARY KEY, account TEXT NOT NULL, role TEXT NOT NULL,
    secret_hash TEXT NOT NULL UNIQUE, token_hash TEXT UNIQUE, expires_at REAL NOT NULL,
    seat_quota INTEGER NOT NULL, lease_quota INTEGER NOT NULL, revoked_at REAL);
CREATE UNIQUE INDEX IF NOT EXISTS fleet_active_invite_role ON fleet_invites(account,role) WHERE revoked_at IS NULL;
CREATE TABLE IF NOT EXISTS fleet_rates(
    principal TEXT, operation TEXT, window INTEGER, count INTEGER,
    PRIMARY KEY(principal,operation));
CREATE TABLE IF NOT EXISTS fleet_dependencies(
    task_id TEXT, prerequisite TEXT, PRIMARY KEY(task_id,prerequisite));
CREATE TABLE IF NOT EXISTS fleet_task_material(
    task_id TEXT PRIMARY KEY, packet_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fleet_attempts(
    task_id TEXT, generation INTEGER, seat_id TEXT, principal TEXT, started_at REAL, ended_at REAL,
    queued_seconds REAL, outcome TEXT NOT NULL, PRIMARY KEY(task_id,generation));
CREATE TABLE IF NOT EXISTS fleet_receipts(
    task_id TEXT PRIMARY KEY, generation INTEGER NOT NULL, seat_id TEXT NOT NULL, principal TEXT NOT NULL,
    submission_sha TEXT NOT NULL, receipt_id TEXT NOT NULL UNIQUE, replays INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS fleet_recomputations(
    task_id TEXT NOT NULL, principal TEXT NOT NULL, node_id TEXT NOT NULL,
    receipt_json TEXT NOT NULL, PRIMARY KEY(task_id,principal), UNIQUE(task_id,node_id));
CREATE TABLE IF NOT EXISTS fleet_metrics(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS fleet_public_snapshot(
    id INTEGER PRIMARY KEY CHECK(id=1), snapshot_json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS fleet_task_leases ON tasks(seat_id,status,lease_until);
CREATE INDEX IF NOT EXISTS fleet_seat_node ON seats(node_id);
CREATE INDEX IF NOT EXISTS fleet_claim_status ON claims(status,created_at);
"""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class InviteIn(StrictModel):
    account: str = Field(min_length=1, max_length=100)
    role: Literal['analyst', 'redteam', 'observer']
    expires_in_hours: int = Field(default=168, ge=1, le=720)
    seat_quota: int = Field(default=2, ge=1, le=12)
    lease_quota: int = Field(default=1, ge=1, le=6)


class RedeemIn(StrictModel):
    code: str = Field(min_length=32, max_length=96)


class ReplayRule(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    receipt_sha: str = Field(pattern='^[a-f0-9]{64}$')
    case_id: str = Field(min_length=1, max_length=240)
    field: str = Field(pattern=r'^[\w-]+(?:\.[\w-]+)*$', max_length=200)
    operation: Literal['value', 'mean', 'min', 'max', 'sum', 'difference']
    subtract_field: str = Field(default='', pattern=r'^(?:[\w-]+(?:\.[\w-]+)*)?$', max_length=200)
    tolerance: float = Field(ge=0, le=1e3, allow_inf_nan=False)


class CounterexampleReference(StrictModel):
    run_id: str = Field(min_length=1, max_length=128)
    receipt_sha: str = Field(pattern='^[a-f0-9]{64}$')
    artifact: str = Field(min_length=1, max_length=400)
    case_id: str = Field(min_length=1, max_length=240)


class ExternalIn(StrictModel):
    # This is a separate explicit approval by the research administrator.
    enabled: bool
    counterexamples: list[CounterexampleReference] = Field(default_factory=list, max_length=20)


def replay_value(rule: ReplayRule, row: dict) -> tuple[object, float]:
    def field(path):
        value = row
        for key in path.split('.'):
            if not isinstance(value, dict) or key not in value:
                raise ValueError('档案缺少冻结数值字段')
            value = value[key]
        return value

    value = field(rule.field)
    if rule.operation == 'difference':
        fields = [number(value), number(field(rule.subtract_field))]
        return fields, fields[0] - fields[1]
    if rule.subtract_field:
        raise ValueError('subtract_field 只用于 difference')
    if rule.operation == 'value':
        return value, number(value)
    if not isinstance(value, list) or not 1 <= len(value) <= 2048:
        raise ValueError('冻结字段必须为有界数值数组')
    values = [number(x) for x in value]
    functions = {'mean': statistics.fmean, 'min': min, 'max': max, 'sum': math.fsum}
    return values, functions[rule.operation](values)


def number(value) -> float:
    if type(value) not in (int, float) or not -1e20 <= value <= 1e20:
        raise ValueError('需要有限的有界数值')
    return float(value)


class RegistryProject(StrictModel):
    strategy: str = Field(default='', max_length=2000)
    current_bottleneck: str = Field(default='', max_length=2000)
    next_decision: str = Field(default='', max_length=2000)


class RegistryRejection(StrictModel):
    id: str = Field(min_length=1, max_length=80, pattern='^[A-Za-z0-9._-]+$')
    name: str = Field(min_length=1, max_length=200)
    status_reason: str = Field(min_length=1, max_length=1000)
    reopen_criteria: str = Field(default='', max_length=1000)


class PublicSnapshot(StrictModel):
    schema_version: Literal['fleet_public_registry.v1'] = Field(alias='schema')
    version: str = Field(min_length=1, max_length=80, pattern='^[A-Za-z0-9._-]+$')
    project: RegistryProject = Field(default_factory=RegistryProject)
    bounded_rejected: list[RegistryRejection] = Field(default_factory=list, max_length=100)


class PublishSnapshot(StrictModel):
    snapshot: PublicSnapshot
    expected_sha: str = Field(pattern='^[a-f0-9]{64}$')
    previous_sha: str = Field(default='', pattern='^([a-f0-9]{64})?$')
