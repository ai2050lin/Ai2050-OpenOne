"""Freeze and test local attribution of red/blue binding on an independent long-prompt panel."""

from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / 'deploy/storage_policy.json').is_file())
SCRIPT = ROOT / 'tests/glm5/color_atlas_gradient.py'
sys.path[:0] = [str(ROOT), str(SCRIPT.parent)]

from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from long_color_binding import MODEL, SNAPSHOT, checked_model_snapshot, ci, gate, jsonl, progress, score
from long_color_binding_material import NOTES, COLORS, prompt_for, spans, validate_pair
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


OUT = ROOT / 'tests/glm5/result/color_atlas_gradient_14b_v2'
SOURCE = ROOT / 'tests/glm5/result/long_color_binding_14b_v1'
OLD_RUN = 'routine-run-p9ydtqc5-1795591507875018600'
CALIBRATION_RUN = 'routine-run-i7ux_2l4-1795594973851644800'
SEED = 31052901
SPLITS = {'pilot': 16, 'discovery': 32, 'confirm': 64, 'heldout_frame': 64}
BATCH = 4
PAD_WIDTH = 736
HEAD_BLOCK, RECEIVER_BLOCK = 29, 36
MIN_GAIN = .02
MAX_REPLAY_ERROR = .20
MIN_EFFECT = .10


def sources():
    paths = (SCRIPT, SCRIPT.with_name('long_color_binding.py'),
             SCRIPT.with_name('long_color_binding_material.py'), SCRIPT.with_name('kv_bf_q14.py'),
             SCRIPT.with_name('kv_length_shape.py'))
    return {path.relative_to(ROOT).as_posix(): file_sha(path) for path in paths}


def new_frame(tok, row, assigned, target):
    user_input = row['input'].splitlines()
    user_input[0] = '调拨复查册。以下是按时间归档的资产操作记录、库存说明和设备交接备注。'
    user_input[-1] = f"复核时只需填一个颜色。请问外壳属于 {row['labels'][target]} 的那件物品，登记中标的是哪种颜色？"
    user_input = '\n'.join(user_input)
    prompt = tok.apply_chat_template([{'role': 'user', 'content': user_input}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    records = {f'record{i}': f"工单核验［{row['labels'][i]}］，外壳标记为「{color}」。"
               for i, color in enumerate(assigned)}
    ranges = spans(encoded['offset_mapping'], prompt, records)
    slots = []
    for literal, color in zip(records.values(), assigned, strict=True):
        start = prompt.index(literal) + literal.index(color)
        slots.append(next(i for i, (a, b) in enumerate(encoded['offset_mapping']) if a <= start < b))
    row.update(input=user_input, prompt=prompt,
               token=dict(ids=encoded['input_ids'], slots=slots, regions=ranges, read=len(encoded['input_ids'])-1))


def material(tok):
    options = {color: [tok.encode(label, add_special_tokens=False) for label in (color, color+'色')] for color in COLORS}
    if any(len(ids) != 1 for choices in options.values() for ids in choices):
        raise ValueError('single-token color groups required')
    choices = {color: [ids[0] for ids in ids_list] for color, ids_list in options.items()}
    rows = []
    for split_number, (split, count) in enumerate(SPLITS.items()):
        for i in range(count):
            code = 610000 + 10000 * split_number + i
            notes = random.Random(SEED + code).sample(NOTES, len(NOTES))
            target = i % 2
            early = (i // 2) % 2 == 0
            length = ('standard', 'extended')[(i // 4) % 2]
            frame = 'transfer-review' if split == 'heldout_frame' else 'register'
            family = f'cg-{split}-{i:03d}'
            pair = []
            for arm in range(2):
                assigned = COLORS if arm == 0 else COLORS[::-1]
                row = prompt_for(tok, code, target, assigned, notes, length, 'register' if frame == 'register' else 'dispatch', early)
                if frame != 'register':
                    new_frame(tok, row, assigned, target)
                if not 480 <= len(row['token']['ids']) <= PAD_WIDTH:
                    raise ValueError(f'token budget failure for {family}')
                row.update(case_id=f'{family}-{arm}', family_id=family, split=split, arm=arm, frame=frame,
                           length=length, target=target, early=early, choices=choices,
                           expected=assigned[target], assigned=assigned)
                pair.append(row)
            validate_pair(pair)
            rows.extend(pair)
    return rows


def prepare():
    from transformers import AutoTokenizer

    checked_dir(OUT, 2**30, operation='色彩归因复测的材料预算')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = material(tok)
    previous = file_sha(SOURCE / 'plan.json')
    question = OUT / 'questions.jsonl'
    jsonl(question, rows)
    qsha = file_sha(question)
    code = sources()
    settings = {
        'source_run': OLD_RUN, 'source_plan_file_sha256': previous, 'files': code, 'stage_counts': SPLITS,
        'failed_numeric_run': CALIBRATION_RUN, 'replay': 'full-sequence BF16 shape with cached per-layer native prefix',
        'head_block': HEAD_BLOCK, 'receiver_block': RECEIVER_BLOCK, 'receiver_units': 8,
        'fixed_contrast': 'logsumexp red minus logsumexp blue',
        'prediction': 'donor-minus-clean activation dot margin gradient',
        'intervention_target': 'exact donor substitution for a frozen query Head and an 8-unit MLP group',
        'baseline': 'opponent-oriented discovery mean; opponent-oriented least squares on raw displacement norm',
        'thresholds': {'behavior': .75, 'prediction_min_mse_gain': MIN_GAIN, 'replay_max_abs_margin': MAX_REPLAY_ERROR,
                       'causal_min_abs_logit_effect': MIN_EFFECT, 'dose_ratio': [.9, 1.1]},
    }
    plan = {
        'schema': 'research_test_plan.v1', 'kind': 'real',
        'title': '长档案红蓝绑定：Qwen3-14B 同形状归因与替换验证',
        'objective': '验证末位原生 Head 和单元组的局部梯度是否预测其真实颜色分差干预效应。',
        'principle': '固定长档案和问题，只交换两条记录的红蓝归属。用已出现颜色与分差的同题末位梯度预报同家族供体替换。',
        'hypothesis': 'B29 查询 Head 与 B36 MLP 小组的梯度，在未见家族和句式预测真实替换效果，超过原值量与平均效应。',
        'alternatives': 'BF16 读出与可微回放失配、供体原值位移、答案先验、同层等幅非特异效应、下游补偿。',
        'criteria': '冻结行为门为各长度和位置格三项至少 .75。技术门：查询单步原生重算的首选 token 一致且分差误差不超过 .20 logit。留出家族和未见句式均至少降低两基线 2% 家族 MSE，且区间下界大于 0。冻结的两个部件分别报告。后续原生干预仅对过门部件执行，匹配剂量 0.9 至 1.1，实际效应至少 0.10 logit 且家族区间下界大于 0。保存所有门失败。',
        'domains': ['KN'], 'family_ids': ['context-color-binding', 'record-lookup', 'long-context-color-binding'],
        'dataset': {'id': 'long-color-binding-14b-grad-donor', 'revision': '2', 'case_count': len(rows),
                    'content_sha256': qsha, 'questions_file_sha256': qsha,
                    'split_manifest_sha256': digest([(r['family_id'], r['split'], r['frame']) for r in rows]),
                    'exposure': 'v1 pilot exposed for numeric calibration only; no v1 forward in discovery or either holdout'},
        'acquisition': {'model_id': 'Qwen3-14B', 'model_snapshot': SNAPSHOT, 'precision': 'native BF16 weights and activations; FP32 score',
                        'tokenizer_sha256': file_sha(MODEL / 'tokenizer.json'), 'inputs_sha256': digest([r['token']['ids'] for r in rows]),
                        'entrypoint_sha256': file_sha(SCRIPT),
                        'questions_file_sha256': qsha, 'seed': SEED, 'code_sha256': digest(code),
                        'environment_sha256': digest(runtime_identity()),
                        'generation': {'steps': 1, 'batch': BATCH, 'padding': PAD_WIDTH, 'thinking': False, 'script_args': ['collect']},
                        'capture': {'layers': list(range(HEAD_BLOCK, 40)), 'readouts': ['last input token'],
                                    'targets': [f'B{HEAD_BLOCK}/H0', f'B{RECEIVER_BLOCK}/U0'],
                                    'boundary': 'native query Head Z and MLP activation; layer-checked vector Jacobian gradients'}},
        'analysis': {'method_version': 'color-atlas-grad-donor.v2', 'selection': settings,
                     'code_sha256': digest(code), 'scoring_sha256': digest(settings),
                     'required_artifact_roles': ['questions', 'protocol', 'case_results', 'results', 'native_field']},
        'entrypoint_sha256': file_sha(Path(__file__)), 'execution_args': ['collect'],
    }
    validate_plan(plan)
    save(OUT / 'plan.json', plan)
    print(json.dumps({'families': SPLITS, 'plan_sha256': digest(plan), 'questions_sha256': qsha}, ensure_ascii=False), flush=True)


def select_site(tensor, read):
    return tensor[tensor.new_tensor(range(len(read)), dtype=read.dtype), read]


def prefill(model, rows, started, *, capture=True):
    from kv_length_shape import packet

    t = model.t
    with t.no_grad():
        panels = [packet(model, group, PAD_WIDTH) for group in batched(rows, BATCH)]
        for panel in panels:
            panel['layers'] = {}
        for j in range(len(model.layers)):
            if j % 6 == 0:
                progress('prefill', j, len(model.layers), started, model)
            with model.block(j) as layer:
                for p in panels:
                    x = p['x'].cuda()
                    q, k, v = model.qkv(layer, x, [a.cuda() for a in p['angles']])
                    if capture and j >= HEAD_BLOCK:
                        p['layers'][j] = p['x']
                    z = model.attention(layer, q, k, v, p['mask'].cuda())
                    p['x'] = model.residual(layer, x, z).cpu()
        for p in panels:
            p['final'] = select_site(p.pop('x'), p['c'])
            p['baseline'] = model.logits(p['final'].cuda()).float().cpu().numpy()
            if not capture:
                p.pop('mask')
                p.pop('angles')
    return panels


def query_step(model, layer, panel, block, query, transform=None):
    t = model.t
    site = (t.arange(len(query), device=query.device), panel['c'].cuda())
    x = panel['layers'][block].cuda().index_put(site, query)
    q, k, v = model.qkv(layer, x, [angle.cuda() for angle in panel['angles']])
    heads = model.attention(layer, q, k, v, panel['mask'].cuda())
    z = heads[site]
    head = transform('head', z) if transform else z
    written = heads.index_put(site, head)
    post = x + layer.self_attn.o_proj(written.reshape(*x.shape[:-1], model.width).contiguous())
    u = layer.post_attention_layernorm(post)
    activation = layer.mlp.act_fn(layer.mlp.gate_proj(u)) * layer.mlp.up_proj(u)
    a = activation[site]
    intermediate = transform('mlp', a) if transform else a
    out = post + layer.mlp.down_proj(activation.index_put(site, intermediate))
    return out[site], z, a


def margin(logits, choices):
    logits = logits.float()
    return logits[:, choices['红']].logsumexp(-1) - logits[:, choices['蓝']].logsumexp(-1)


def gradients(model, panels, started):
    t = model.t
    choices = panels[0]['rows'][0]['choices']
    for p in panels:
        final = p['final'].cuda().requires_grad_()
        value = margin(model.logits(final), choices)
        p['back'] = t.autograd.grad(value.sum(), final)[0].cpu()
        p['native'] = {}
    for j in reversed(range(HEAD_BLOCK, len(model.layers))):
        if j % 4 == 0:
            progress('query gradient', len(model.layers)-j, len(model.layers)-HEAD_BLOCK, started, model)
        with model.block(j) as layer:
            for p in panels:
                query = select_site(p['layers'][j], p['c']).cuda().requires_grad_()
                out, z, a = query_step(model, layer, p, j, query)
                g, gz, ga = t.autograd.grad(out, (query, z, a), p['back'].cuda())
                if j == HEAD_BLOCK:
                    p['native']['head'] = (z.detach().float().cpu().numpy(), gz.float().cpu().numpy())
                if j == RECEIVER_BLOCK:
                    p['native']['mlp'] = (a.detach().float().cpu().numpy(), ga.float().cpu().numpy())
                p['back'] = g.cpu()


def substitute(tensor, indices, donor=None):
    if donor is None:
        donor = tensor[np.arange(len(tensor)) ^ 1][:, indices]
    current = tensor.clone()
    current[:, indices] = donor
    return current


def run_tail(model, panels, edits, started):
    t = model.t
    choices = panels[0]['rows'][0]['choices']
    variants = [[select_site(p['layers'][HEAD_BLOCK], p['c']) for p in panels] for _ in edits]
    with t.no_grad():
        for j in range(HEAD_BLOCK, len(model.layers)):
            if j % 4 == 0:
                progress('exact query substitutions', j-HEAD_BLOCK, len(model.layers)-HEAD_BLOCK, started, model)
            with model.block(j) as layer:
                for panel_index, p in enumerate(panels):
                    for edit, current in zip(edits, variants, strict=True):
                        def transform(kind, tensor):
                            if (j, kind) not in edit:
                                return tensor
                            indices, mode = edit[j, kind]
                            donor = None
                            if mode == 'native':
                                donor = t.as_tensor(p['native'][kind][0][:, indices], device=tensor.device, dtype=tensor.dtype)
                            return substitute(tensor, indices, donor)
                        x, _, _ = query_step(model, layer, p, j, current[panel_index].cuda(), transform)
                        current[panel_index] = x.cpu()
        return [
            [(margin(z, choices).cpu().numpy(), z.argmax(-1).cpu().numpy())
             for z in (model.logits(vec.cuda()) for vec in current)] for current in variants
        ]


def displacement(panel, kind):
    acts, gradient = panel['native'][kind]
    return acts[np.arange(len(acts)) ^ 1] - acts, gradient


def pick(panels):
    head_score, mlp_score = [], []
    for p in panels:
        d, g = displacement(p, 'head')
        head_score.append(np.abs((d*g).sum(axis=-1)).mean(axis=0))
        d, g = displacement(p, 'mlp')
        mlp_score.append(np.abs(d*g).mean(axis=0))
    return {'head': int(np.argmax(np.mean(head_score, axis=0))),
            'mlp': np.argsort(np.mean(mlp_score, axis=0))[-8:].tolist()}


def measures(panels, chosen, functional):
    out = []
    for i, p in enumerate(panels):
        base = functional[0][i][0]
        for col, kind, index in ((1, 'head', chosen['head']), (2, 'mlp', chosen['mlp'])):
            delta, grad = displacement(p, kind)
            delta, grad = delta[:, index], grad[:, index]
            logits = functional[col][i][0]
            for k, row in enumerate(p['rows']):
                orientation = 1 if row['expected'] == '蓝' else -1
                out.append({'case_id': row['case_id'], 'family_id': row['family_id'], 'component': kind,
                            'prediction': float(np.dot(delta[k], grad[k])),
                            'dose_proxy': float(np.linalg.norm(delta[k])),
                            'orientation': orientation, 'observed': float(logits[k]-base[k])})
    return out


def fits(discovery):
    fit = {}
    for kind in ('head', 'mlp'):
        rows = [item for item in discovery if item['component'] == kind]
        y = np.array([r['observed']*r['orientation'] for r in rows])
        x = np.array([[1, r['dose_proxy']] for r in rows])
        fit[kind] = {'mean': float(y.mean()), 'dose': np.linalg.lstsq(x, y, rcond=None)[0].tolist()}
    return fit


def predict_gate(records, baselines):
    results = {}
    for kind, fit in baselines.items():
        rows = [item for item in records if item['component'] == kind]
        orientation = np.array([r['orientation'] for r in rows])
        x = np.array([[1, r['dose_proxy']] for r in rows])
        y = np.array([r['observed'] for r in rows])
        estimates = {'gradient': [r['prediction'] for r in rows],
                     'mean': fit['mean']*orientation, 'dose': (x @ fit['dose'])*orientation}
        losses = {k: ((y-p)**2).reshape(-1, 2).mean(1) for k, p in estimates.items()}
        mse = {k: float(v.mean()) for k, v in losses.items()}
        compare = {}
        for key in ('mean', 'dose'):
            interval = ci(losses[key]-losses['gradient'])
            gain = 1-mse['gradient']/max(mse[key], 1e-12)
            compare[key] = {'gain': gain, 'ci95': interval, 'passed': bool(gain >= MIN_GAIN and interval[0] > 0)}
        results[kind] = {'mse': mse, 'compare': compare, 'passed': all(a['passed'] for a in compare.values())}
    return results


def inspect_panels(model, panels, started, chosen):
    gradients(model, panels, started)
    trial = chosen or pick(panels)
    functional = run_tail(model, panels, ({}, {(HEAD_BLOCK, 'head'): (trial['head'], 'donor')},
                         {(RECEIVER_BLOCK, 'mlp'): (trial['mlp'], 'donor')}), started)
    return trial, functional


def collect():
    path = Path(os.environ['AI2050_TEST_QUESTIONS'])
    directory = Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan, registry, preflight = (json.loads((path.parent/name).read_bytes()) for name in (
        'protocol.json', 'review.json', 'preflight.json'))
    if (registry.get('archive_state') != 'pending' or not registry.get('server_run_id')
            or preflight.get('plan_sha256') != digest(plan) or not preflight.get('preflight_id')
            or sources() != plan['analysis']['selection']['files'] or file_sha(path) != plan['dataset']['questions_file_sha256']):
        raise ValueError('required matching archive preflight, registration, material and source hashes')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for pair in batched(rows, 2):
        validate_pair(pair)
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    run_id = registry['server_run_id']
    print(json.dumps({'stage': 'registered', 'run': run_id}, ensure_ascii=False), flush=True)
    checked_model_snapshot()
    result = {'run_id': run_id, 'state': 'started', 'behavior': {}, 'numeric': {}, 'prediction': {}}
    scored, all_measured, artifacts = [], [], []
    chosen = baselines = None
    with GpuLease():
        model = Engine()
        model.model.requires_grad_(False)
        try:
            for split in SPLITS:
                started = time.monotonic()
                subset = [row for row in rows if row['split'] == split]
                large = split in ('confirm', 'heldout_frame')
                panels = prefill(model, subset, started, capture=not large)
                observed = [row for p in panels for row in score(p['rows'], p['baseline'], model.tok, run_id)]
                scored.extend(observed)
                result['behavior'][split] = gate(observed)
                if not result['behavior'][split]['passed']:
                    result['state'] = 'behavior_stopped:' + split
                    break
                field_parts, measured = {}, []
                error, same = 0., True
                for offset in range(0, len(subset), 32 if large else len(subset)):
                    if large:
                        del panels
                        panels = prefill(model, subset[offset:offset+32], started)
                    trial, functional = inspect_panels(model, panels, started, chosen)
                    scores = np.concatenate([r[0] for r in functional[0]])
                    top = np.concatenate([r[1] for r in functional[0]])
                    rows_here = observed[offset:offset+len(scores)]
                    error = max(error, max(abs(float(row['red_minus_blue']) - float(value))
                                           for row, value in zip(rows_here, scores, strict=True)))
                    same = same and all(row['actual_token_id'] == actual for row, actual in zip(rows_here, top, strict=True))
                    measured.extend(measures(panels, trial, functional))
                    for kind in ('head', 'mlp'):
                        for index, field in enumerate(('activation', 'gradient')):
                            field_parts.setdefault(f'{kind}_{field}', []).extend(p['native'][kind][index] for p in panels)
                    if large:
                        print(json.dumps({'stage': split, 'completed': offset+len(scores), 'total': len(subset),
                                          'max_margin_error': error}, ensure_ascii=False), flush=True)
                result['numeric'][split] = {'max_margin_error': error, 'top1_identical': same}
                field_name = f'attribution-{split}.npz'
                np.savez(directory/field_name, case_ids=np.array([r['case_id'] for r in subset]),
                         **{field: np.concatenate(parts) for field, parts in field_parts.items()})
                artifacts.append(dict(path=field_name, role='native_field', retention='important'))
                if error > MAX_REPLAY_ERROR or not same:
                    result['state'] = 'numeric_stopped:' + split
                    break
                all_measured.extend({**r, 'split': split, 'candidate': trial} for r in measured)
                if split == 'discovery':
                    chosen, baselines = trial, fits(measured)
                    frozen = {'candidate': chosen, 'baseline': baselines, 'plan_sha256': digest(plan),
                              'discovery_data_sha256': file_sha(directory/field_name)}
                    save(directory/'candidate.json', frozen)
                    artifacts.append(dict(path='candidate.json', role='reproducibility', retention='important'))
                if split in ('confirm', 'heldout_frame'):
                    result['prediction'][split] = predict_gate(measured, baselines)
                print(json.dumps({'stage': split, 'views': len(subset), 'numeric': result['numeric'][split],
                                  'prediction': result['prediction'].get(split)}, ensure_ascii=False), flush=True)
        finally:
            model.close()
    if result['state'] == 'started':
        passes = {kind: all(result['prediction'][split][kind]['passed'] for split in ('confirm', 'heldout_frame'))
                  for kind in ('head', 'mlp')}
        result['state'] = 'prediction_passed' if any(passes.values()) else 'prediction_stopped'
        result['passed_components'] = passes
    result['candidate'] = chosen
    result['unverified'] = ['source-token edges', 'matched multi-edge ablation', 'native receiver restoration', 'VPD', 'other colors']
    jsonl(directory/'case_results.jsonl', scored)
    if all_measured:
        jsonl(directory/'substitutions.jsonl', all_measured)
        artifacts.append(dict(path='substitutions.jsonl', role='derived', retention='important'))
    save(directory/'artifacts.json', {'schema': 'research_test_files.v1', 'files': artifacts})
    save(directory/'conclusion.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    {'prepare': prepare, 'collect': collect}[sys.argv[1]]()
