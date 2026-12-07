"""Reanalyse the exposed U16269 confirmation captures; CPU and archived inputs only."""

from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile

import numpy as np

import b39_role_execute as execution
import b39_role_panel as panel
import b39_role_score as scoring
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest


BASE = panel.OUT / 'registered-execution-dose-v2'
RAW = BASE / 'confirm-natural'
SCORED = BASE / 'confirm-natural-score-recovery'
DEST = BASE / 'confirm-role-diagnostic-v1'
RUN = 'q14-16269-roles-f16be295-dose-v2-role-diagnostic-v1'
ENDPOINTS = ('G', 'H', 'U', 'A', 'M', 'logp_blue', 'logp_yellow', 'green_over_blue', 'margin')
N_BOOT = 20000
BOOT_SEED = 1626908
SILU_MIN = -1.278464542761074


def verified_source(client, directory, required_names):
    run_id = panel.read(directory / 'registration.json')['id']
    previous = panel.read(directory / 'server-receipt.json')
    remote = client.request(f'/runs/{run_id}/receipt?verify=true')
    accepted = remote['receipt_sha256'] == previous['receipt_sha256']
    if not (accepted and remote['readback_verified'] and remote['archive_state'] == 'server_verified'):
        raise ValueError('previous source is not available at its verified receipt')
    objects = {item['name']: item['sha256'] for item in remote['artifacts']}
    for name in required_names:
        if panel.file_sha(directory / name) != objects[name]:
            raise ValueError(f'local source differs from archived object: {name}')
    return run_id, remote['receipt_sha256'], objects


def register(client, dest, prior, raw_id, raw_receipt, scored_id, scored_receipt):
    sources = [Path(__file__), Path(scoring.__file__), Path(panel.__file__),
               Path(execution.__file__), panel.DESIGN]
    hashes = {path.name: panel.file_sha(path) for path in sources}
    selection = {
        'stage': 'confirm-exposed-cpu-diagnostic', 'source_run': raw_id,
        'source_receipt': raw_receipt, 'scored_run': scored_id, 'scored_receipt': scored_receipt,
        'freeze_sha256': prior['analysis']['selection']['freeze_sha256'],
        'roles': panel.PAIRS, 'bootstrap_draws': N_BOOT, 'bootstrap_seed': BOOT_SEED,
        'intervals': 'descriptive percentile 95%, family means, resample whole families within order',
        'scopes': ['each swapped color token', 'role vs row with same-position cross-family comparison',
                   'natural SiLU state and product decomposition', 'blue/yellow log probabilities'],
    }
    plan = prior | {
        'title': 'B39/U16269 已曝光确认集逐题诊断 · 行位、旁注色与门值乘积',
        'objective': '复用已曝光确认集，定位旁注色效应的行位限制和目标 A 的乘积来源。',
        'principle': '逐对核验单 token；同一家族两问法取均值；按六种行序做家族 bootstrap。',
        'hypothesis': '旁注色可经词、位置和角色改变分数；目标 A 由两端原生乘积决定。',
        'alternatives': '词效应、邻近位置、有效性角色及弱使用作废记录；存档不含路径干预。',
        'criteria': '逐对复算并与旧评分来源比对，报告条件分布和近反例；只作事后诊断。',
        'analysis': {'method_version': RUN, 'code_sha256': digest(hashes),
                     'scoring_sha256': hashes[Path(__file__).name], 'selection': selection,
                     'required_artifact_roles': [*execution.CORE, 'native_field']},
    }
    save(dest / 'protocol.json', plan)
    checked = client.preflight(plan)
    save(dest / 'preflight.json', checked)
    old_key = panel.read(RAW / 'registration.json')['acquisition_key']
    if checked['acquisition_key'] != old_key:
        raise ValueError('diagnostic changed the acquisition identity')
    if any('same_analysis_key' in match['reasons'] for match in checked['matches']):
        raise ValueError('exact analysis is already registered')
    reg = client.start(checked, RUN, 'analysis_only',
                       '逐题诊断已公开确认数据的行位、概率及门值乘积。无新输入、无模型前向、锁箱封存。', raw_id)
    save(dest / 'registration.json', reg)
    if reg['id'] != RUN or reg['state'] != 'running' or reg['plan_sha'] != digest(plan):
        raise ValueError('unexpected analysis-only registration')
    save(dest / 'reproducibility.json', selection | {
        'sources': hashes, 'acquisition_key': old_key, 'model_forwards': 0, 'lockbox_access': False,
        'python': sys.version, 'numpy': np.__version__,
    })
    for path in sources:
        shutil.copyfile(path, dest / path.name)
    return len(checked['matches'])


def read_records(rows, ids, raw_objects, progress):
    archived = {r['case_id']: r for r in panel.lines(SCORED / 'case_results.jsonl')}
    expected = {r['case_id']: r for r in rows}
    bundles = sorted(name for name in raw_objects if name.endswith('.zip') and '-native-' in name)
    if len(archived) != 640 or set(archived) != set(expected) or len(bundles) != 10:
        raise ValueError('confirmation case or bundle coverage differs')
    cases, start = {}, time.monotonic()
    for number, name in enumerate(bundles, 1):
        path = RAW / name
        if panel.file_sha(path) != raw_objects[name]:
            raise ValueError(f'archive bundle checksum mismatch: {name}')
        with ZipFile(path) as bundle:
            for member in sorted(p for p in bundle.namelist() if p.endswith('.sha.json')):
                stem = member.removesuffix('.sha.json')
                stamp = json.loads(bundle.read(member))
                descriptors = bundle.read(stem + '.json')
                scores = bundle.read(stem + '.npz')
                if panel.sha(descriptors) != stamp['records'] or panel.sha(scores) != stamp['scores']:
                    raise ValueError(f'archive shard checksum mismatch: {stem}')
                with np.load(BytesIO(scores), allow_pickle=False) as field:
                    states = field['native_g_h_u_a']
                    logits = field['logits_clean']
                    entries = json.loads(descriptors)
                    if logits.shape[0] != len(entries) or states.shape != (len(entries), 4):
                        raise ValueError(f'archive shard shape mismatch: {stem}')
                    for entry, native, vector in zip(entries, states, logits, strict=True):
                        key = entry['case_id']
                        row, previous = expected[key], archived[key]
                        if key in cases or entry['input_sha256'] != row['input_sha256']:
                            raise ValueError(f'duplicate or mismatched input: {key}')
                        observed = dict(zip(('G', 'H', 'U', 'A'), map(float, native), strict=True))
                        words = scoring.vocab(vector, ids)
                        normalizer = float(np.logaddexp.reduce(vector.astype(np.float64)))
                        case = observed | {
                            'M': words['蓝'] - words['黄'], 'margin': scoring.gold_margin(words, row['gold']),
                            'logp_blue': words['蓝'] - normalizer, 'logp_yellow': words['黄'] - normalizer,
                            'logp_green': words['绿'] - normalizer, 'green_over_blue': words['绿'] - words['蓝'],
                            'answer': entry['answer'], 'ended': entry['ended'], 'first_token': int(vector.argmax()),
                            'correct': bool(entry['ended'] and entry['answer'].strip() in (row['gold'], row['gold']+'色')),
                            'forecast': entry['forecast'], 'capture_bundle': name, 'capture_shard': stem,
                        }
                        verified = ('G', 'H', 'U', 'A', 'M', 'margin', 'answer', 'ended',
                                    'correct', 'first_token', 'forecast')
                        if any(case[k] != previous[k] for k in verified):
                            raise ValueError(f'readout differs from archived score: {key}')
                        cases[key] = case
        elapsed = time.monotonic() - start
        progress(f'Verified bundle {number}/10, {len(cases)}/640 prompts, '
                 f'{elapsed:.1f}s elapsed, {elapsed*(10-number)/number:.1f}s estimated remaining')
    if set(cases) != set(expected):
        raise ValueError('archive shards did not cover every frozen case once')
    return cases


def after_minimum(value):
    return value >= SILU_MIN


def pair_rows(rows, records, ids):
    blocks = defaultdict(dict)
    for row in rows:
        blocks[row['family'], row['frame']][row['case']] = row
    pairs = []
    for (family, frame), arms in sorted(blocks.items()):
        for role, (minus, plus) in panel.PAIRS.items():
            a, b = arms[minus], arms[plus]
            if a['slots'] != b['slots'] or a['order'] != b['order']:
                raise ValueError('pair moved a role position')
            pos = a['slots'][role]
            changed = [i for i, (x, y) in enumerate(zip(a['input_ids'], b['input_ids'], strict=True)) if x != y]
            if changed != [pos] or (a['input_ids'][pos], b['input_ids'][pos]) != (ids['黄'][0], ids['蓝'][0]):
                raise ValueError('pair is not a single frozen yellow-to-blue change')
            before, after = records[a['case_id']], records[b['case_id']]
            delta = {k: after[k] - before[k] for k in ENDPOINTS}
            g0, g1 = before['G'], after['G']
            h0, u0 = before['H'], before['U']
            dh, du = delta['H'], delta['U']
            gate, value, interaction = dh*u0, h0*du, dh*du
            rounding = delta['A'] - (after['H']*after['U'] - h0*u0)
            if not np.isclose(delta['A'], gate + value + interaction + rounding, rtol=0, atol=1e-10):
                raise ValueError('product difference cannot be reconstructed')
            if not np.isclose(delta['M'], delta['logp_blue'] - delta['logp_yellow'], rtol=0, atol=1e-10):
                raise ValueError('blue-yellow margin cannot be reconstructed')
            denom = max(abs(gate), abs(value))
            pairs.append(dict(family=family, frame=frame, role=role, order=a['order'], stratum=a['stratum'],
                              object=a['obj'], line=a['order'].index(role)+1, slot_index=pos,
                              tokens_to_readout=len(a['input_ids'])-1-pos, minus=a['case_id'], plus=b['case_id'],
                              before=before, after=after, delta=delta,
                              product=dict(gate=gate, value=value, interaction=interaction, bf16_rounding=rounding,
                                           gate_symmetric=gate+interaction/2, value_symmetric=value+interaction/2,
                                           relative=abs(delta['A'])/denom if denom >= 1 else None),
                              silu_path=('right' if after_minimum(g0) and after_minimum(g1) else
                                         'left' if not after_minimum(g0) and not after_minimum(g1) else
                                         'left_to_right' if after_minimum(g1) else 'right_to_left'),
                              delta_forecast={k: after['forecast'][k]-before['forecast'][k]
                                              for k in ('G', 'U', 'A', 'role_a', 'lexical')}))
    if len(blocks) != 128 or len(pairs) != 384:
        raise ValueError('pair coverage differs')
    return pairs


def statistics(values):
    data = np.asarray(values, dtype=float)
    return dict(mean=float(data.mean()), p05_median_p95=np.quantile(data, [.05, .5, .95]).tolist(),
                min=float(data.min()), max=float(data.max()), positive=int((data > 0).sum()),
                zero=int((data == 0).sum()), negative=int((data < 0).sum()))


def intervals(keys, estimates, families, draws):
    means_by_order = []
    for order, take in draws.items():
        order_matrix = np.asarray([estimates[family] for family in families[order]])
        means_by_order.append(order_matrix[take].mean(axis=1))
    weights = [len(families[order]) for order in draws]
    values = np.average(means_by_order, axis=0, weights=weights)
    means = np.mean(list(estimates.values()), axis=0)
    return {key: dict(mean=float(mean), ci95=np.quantile(values[:, i], [.025, .975]).tolist())
            for i, (key, mean) in enumerate(zip(keys, means, strict=True))}


def positions(pairs):
    family_order = {r['family']: r['order'] for r in pairs}
    counts = Counter(family_order.values())
    if counts != panel.ORDER_COUNTS:
        raise ValueError('frozen order assignment differs')
    families = {order: sorted(f for f, o in family_order.items() if o == order) for order in sorted(counts)}
    rng = np.random.default_rng(BOOT_SEED)
    draws = {order: rng.integers(len(names), size=(N_BOOT, len(names))) for order, names in families.items()}
    keys = ('G', 'H', 'U', 'A', 'M', 'logp_blue', 'logp_yellow', 'green_over_blue', 'margin')
    grouped = defaultdict(list)
    for p in pairs:
        grouped[p['role'], p['family']].append(p)
    data = {role: {} for role in panel.ROLES}
    for (role, family), items in grouped.items():
        if {p['frame'] for p in items} != {'F1', 'F2'} or len(items) != 2:
            raise ValueError('family does not have the two frozen frames')
        data[role][family] = np.mean([[p['delta'][k] for k in keys] for p in items], axis=0)
    rows, differences = {}, {}
    for role in panel.ROLES:
        rows[role] = {}
        for line in (1, 2, 3):
            use = {o: d for o, d in draws.items() if o.index(role)+1 == line}
            selected = [f for o in use for f in families[o]]
            ds = {f: data[role][f] for f in selected}
            samples = [p for p in pairs if p['role'] == role and p['line'] == line]
            frames = {frame: {k: float(np.mean([p['delta'][k] for p in samples if p['frame'] == frame]))
                              for k in keys} for frame in ('F1', 'F2')}
            rows[role][line] = dict(n=len(ds), metrics=intervals(keys, ds, families, use), frames=frames,
                                    tokens_to_readout={frame: [min(dist), max(dist)]
                                    for frame in frames if (dist := [p['tokens_to_readout'] for p in samples
                                                                    if p['frame'] == frame])})
        means, boot = [], []
        for line in (1, 3):
            orders = [o for o in draws if o.index(role)+1 == line]
            means_by_order, weights = [], []
            for o in orders:
                weights.append(len(families[o]))
                matrix = np.asarray([data[role][f] for f in families[o]])
                means_by_order.append(matrix[draws[o]].mean(axis=1))
            means.append(np.asarray([rows[role][line]['metrics'][k]['mean'] for k in keys]))
            boot.append(np.average(means_by_order, axis=0, weights=weights))
        differences[role] = {k: dict(mean=float(d), ci95=np.quantile(boot[1][:, i]-boot[0][:, i], [.025, .975]).tolist())
                             for i, (k, d) in enumerate(zip(keys, means[1]-means[0], strict=True))}

    paired = {f: data['C'][f]-data['N'][f] for f in family_order}
    by_order = {order: dict(n=n, means={role: dict(zip(keys, np.mean([data[role][f] for f in families[order]],
                                                                   axis=0).tolist(), strict=True))
                                       for role in ('C', 'N')}) for order, n in sorted(counts.items())}
    adjusted = {line: {key: rows['C'][line]['metrics'][key]['mean']-rows['N'][line]['metrics'][key]['mean']
                       for key in keys} for line in (1, 2, 3)}
    return dict(by_line=rows, line3_minus_line1=differences, by_order=by_order,
                paired_C_minus_N=intervals(keys, paired, families, draws), same_line_C_minus_N=adjusted,
                role_means={role: intervals(keys, data[role], families, draws) for role in panel.ROLES},
                foreground_swap_note='Same-line role comparisons use different families. Role and local status text remain linked.')


def summarize(pairs, records):
    roles = {}
    for role in panel.ROLES:
        pp = [p for p in pairs if p['role'] == role]
        by_family = defaultdict(list)
        for p in pp:
            by_family[p['family']].append(p)
        pp_delta = [p['delta'] for p in pp]
        roles[role] = {
            'pairs': len(pp), 'endpoints': {k: statistics([p[k] for p in pp_delta]) for k in ENDPOINTS},
            'both_frames_positive': {k: sum(all(p['delta'][k] > 0 for p in family) for family in by_family.values())
                                     for k in ENDPOINTS},
            'G_U_M_positive': sum(all(p[k] > 0 for k in ('G', 'U', 'M')) for p in pp_delta),
            'G_U_M_positive_both_frames': sum(all(p['delta'][k] > 0 for p in family for k in ('G', 'U', 'M'))
                                             for family in by_family.values()),
            'G_up_H_down': sum(p['G'] > 0 and p['H'] < 0 for p in pp_delta),
            'silu_paths': dict(Counter(p['silu_path'] for p in pp)),
            'silu_path_effects': {name: {k: statistics([p['delta'][k] for p in pp if p['silu_path'] == name])
                                         for k in ('G', 'H', 'U', 'A')}
                                  for name in sorted({p['silu_path'] for p in pp})},
            'levels': {arm: {k: statistics([p[arm][k] for p in pp]) for k in ('G', 'H', 'U', 'A', 'green_over_blue')}
                       for arm in ('before', 'after')},
            'product': {key: statistics([p['product'][key] for p in pp if p['product'][key] is not None])
                        for key in pp[0]['product'] if any(p['product'][key] is not None for p in pp)},
            'forecast_deltas': {key: statistics([p['delta_forecast'][key] for p in pp])
                                for key in pp[0]['delta_forecast']},
            'forecast_A_abs_error': statistics([abs(p['delta']['A']-p['delta_forecast']['A']) for p in pp]),
            'delta_A_outside_frozen_band': sum(not scoring.in_region(p['delta']['A'], panel.NATURAL[role]['A']) for p in pp),
            'after_answer_counts': dict(Counter(p['after']['answer'] for p in pp)),
            'examples': {k: {'largest': max(pp, key=lambda p: p['delta'][k])['plus'],
                             'smallest': min(pp, key=lambda p: p['delta'][k])['plus']}
                         for k in ('G', 'U', 'A', 'M')},
        }
    return dict(questions=len(records), all_correct=sum(r['correct'] for r in records.values()),
                roles=roles, position=positions(pairs), lockbox_access=False, model_forwards=0,
                interpretation_scope='Post-hoc description of known confirmation data, no causal mediation inference.')


def main():
    client = execution.connection()
    raw_id, raw_receipt, objects = verified_source(client, RAW, ('protocol.json', 'questions.jsonl'))
    scored_id, scored_receipt, _ = verified_source(client, SCORED, ('case_results.jsonl',))
    prior = panel.read(RAW / 'protocol.json')
    dest = panel.check_write(DEST, 20*2**20, operation='U16269 已曝光确认集逐题分析')
    dest.mkdir(exist_ok=False)

    def progress(message):
        print(message, flush=True)
        with (dest / 'worker.log').open('a', encoding='utf-8') as log:
            log.write(message + '\n')

    n = register(client, dest, prior, raw_id, raw_receipt, scored_id, scored_receipt)
    progress(f'Registered {RUN}; {n} preflight matches; CPU-only, lockbox excluded.')
    freeze = panel.OUT / 'freeze.json'
    if panel.file_sha(freeze) != prior['analysis']['selection']['freeze_sha256']:
        raise ValueError('frozen identity differs from source plan')
    metadata = panel.read(freeze)
    if metadata['snapshot'] != prior['acquisition']['model_snapshot']:
        raise ValueError('snapshot identity differs')
    questions = panel.OUT / 'confirm.jsonl'
    if panel.file_sha(questions) != metadata['artifacts']['confirm.jsonl']:
        raise ValueError('confirmation file differs from the original freeze')
    rows = panel.lines(questions)
    source_inputs = prior['acquisition']['inputs_sha256']
    if len(rows) != 640 or digest([r['input_ids'] for r in rows]) != source_inputs:
        raise ValueError('confirmation input list differs from the archived acquisition')
    shutil.copyfile(questions, dest / 'questions.jsonl')
    records = read_records(rows, metadata['answers'], objects, progress)
    pairs = pair_rows(rows, records, metadata['answers'])
    panel.atomic(dest / 'case_results.jsonl', b''.join(panel.canonical(r) for r in pairs))
    save(dest / 'conclusion.json', summarize(pairs, records))
    progress(f'Computed {len(pairs)} single-token comparisons across 64 families, no new model forwards.')
    execution.receipt(client, dest, RUN, 'completed', {'questions': len(rows), 'pairs': len(pairs),
                      'families': 64, 'model_forwards': 0, 'lockbox_access': False, 'post_hoc': True})


if __name__ == '__main__':
    main()
