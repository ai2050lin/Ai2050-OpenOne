"""Authorized CUDA capture of the frozen U16269 experiment. Never runs on import."""
import argparse
from contextlib import nullcontext
import hashlib
import io
from pathlib import Path
import sys
import time

import numpy as np

import b39_role_panel as panel

sys.path.insert(0, str(panel.ROOT/'tests/glm5'))
BATCH = 4
SHAPE = (BATCH, panel.PAD)
GENERATION_ARMS = ('clean', 'zero', 'half', 'rotation', 'matched_unit', 'predicted')


def nearest(value, grid):
    return min(grid, key=lambda point: (abs(point-value), abs(point), point))


def forecasts(rows, predictor, ids):
    import torch

    result = {}
    for row in rows:
        # Both N arms and the shared baseline follow the valid green/yellow query.
        role = {'N+': '绿黄'}.get(row['case'], row['values'][:2])
        g, u, a = predictor['role'][role]
        native = torch.tensor([g, u], dtype=torch.bfloat16)
        product = float(torch.nn.functional.silu(native[0])*native[1])
        lex = panel.lexical_features(row['input_ids'], row['slots'], ids)
        result[row['case_id']] = dict(G=g, U=u, A=product, role_a=a, lexical=float(np.dot(lex, predictor['lexical'])),
                                      constant=predictor['constant'])
    return result


def bits_equal(x, y):
    t = sys.modules['torch']
    return t.equal(x.contiguous().view(t.int16), y.contiguous().view(t.int16))


def prepare(engine, rows, clock):
    t = engine.t
    lengths = t.tensor([len(row['input_ids']) for row in rows], device='cuda')
    tokens = t.tensor([[engine.tok.pad_token_id]*(panel.PAD-len(row['input_ids'])) + row['input_ids']
                       for row in rows], device='cuda')
    index = t.arange(panel.PAD, device='cuda')
    real = index[None] >= (panel.PAD-lengths[:, None])
    attention = real[:, None, None, :] & (index[None, :] <= index[:, None])[None, None]
    pos = (real.cumsum(-1)-1).masked_fill(~real, 1)
    x = engine.decoder.embed_tokens(tokens)
    caches = []
    for layer_id in range(39):
        clock()
        with engine.block(layer_id) as block:
            q, k, v = engine.qkv(block, x, engine.rope(x, pos))
            attention_value = engine.attention(block, q, k, v, attention)
            x = engine.residual(block, x, attention_value)
            caches.append((k.cpu(), v.cpu()))
    return x, attention, pos, caches, real, lengths


def unit_forward(engine, block, x, attention, pos, caches):
    q, k, v = engine.qkv(block, x, engine.rope(x, pos))
    attention_value = engine.attention(block, q, k, v, attention)
    caches.append((k.cpu(), v.cpu()))
    post = x + block.self_attn.o_proj(attention_value.reshape(*x.shape,).contiguous())
    normal = block.post_attention_layernorm(post)
    g, u = block.mlp.gate_proj(normal), block.mlp.up_proj(normal)
    h = block.mlp.act_fn(g)
    mid = h*u
    j = panel.UNIT
    gu = engine.t.stack((g[:, -1, j], h[:, -1, j], u[:, -1, j], mid[:, -1, j]), dim=1)
    return post, mid, gu


def greedy(engine, first, prefix_cache, real, lengths, clock):
    """Continue with original KV. Last-layer edits occur after the prefix K/V is created."""
    t = engine.t
    cache = list(prefix_cache)
    alive = [True]*BATCH
    emitted = [[] for _ in range(BATCH)]
    selected = first.argmax(-1).tolist()
    for step in range(8):
        for i, token in enumerate(selected):
            if alive[i]:
                emitted[i].append(token)
                alive[i] = token not in panel.EOS
        if not any(alive) or step == 7:
            break
        x = engine.decoder.embed_tokens(t.tensor(selected, device='cuda')[:, None])
        pos = (lengths+step)[:, None]
        visible = t.cat((real, t.ones((BATCH, step+1), dtype=t.bool, device='cuda')), dim=1)[:, None, None, :]
        for layer_id in range(40):
            clock()
            with engine.block(layer_id) as block:
                q, k, v = engine.qkv(block, x, engine.rope(x, pos))
                k = t.cat((cache[layer_id][0].cuda(), k), dim=2)
                v = t.cat((cache[layer_id][1].cuda(), v), dim=2)
                x = engine.residual(block, x, engine.attention(block, q, k, v, visible))
                cache[layer_id] = (k.cpu(), v.cpu())
        selected = engine.logits(x[:, -1]).argmax(-1).tolist()
    return [dict(answer=engine.tok.decode(tokens, skip_special_tokens=True), ended=not live, tokens=tokens)
            for tokens, live in zip(emitted, alive, strict=True)]


def rendered_np(tensor):
    return tensor.detach().float().cpu().numpy().copy()


def choose_rotation(clean, zero, case_ids):
    import torch

    control, selected = clean.clone(), []
    for i, case in enumerate(case_ids):
        wanted = (zero[i].float()-clean[i].float())
        dose = float(wanted.norm())
        if dose == 0:
            selected.append('exact_zero')
            continue
        seed = int.from_bytes(hashlib.sha256(f'1626904/{case}'.encode()).digest()[:8], 'big')
        rng = np.random.default_rng(seed)
        direction = torch.as_tensor(rng.standard_normal(len(wanted)), device=clean.device, dtype=torch.float32)
        direction -= (torch.dot(direction, wanted)/torch.dot(wanted, wanted))*wanted
        direction *= dose/direction.norm()
        factors = torch.arange(50, 151, device=clean.device, dtype=torch.float32)/100
        trial = (clean[i].float() + factors[:, None]*direction).to(clean.dtype)
        delta = trial.float()-clean[i].float()
        norms = delta.norm(dim=1)
        errors = (norms-dose).abs()/dose
        angle = (delta@wanted).abs() / (norms*dose).clamp_min(1e-12)
        candidates = [(float(errors[j]), abs(j-50), j) for j in range(101) if
                      float(errors[j]) <= .05 and float(angle[j]) <= .10]
        if candidates:
            idx = min(candidates)[2]
            control[i] = trial[idx]
            selected.append(idx+50)
        else:
            selected.append(None)
    return control, selected


def choose_units(engine, block, mid, clean, zero, render, pool, clock):
    # Reuse the complete native GEMM shape for all trials. Skip duplicate BF16 candidate values.
    t = engine.t
    control = clean.clone()
    selected = [None]*BATCH
    dose = (zero.float()-clean.float()).norm(dim=1)
    pending = dose >= .01
    factors = range(50, 151)
    edit = mid.clone()
    for unit in pool:
        if not bool(pending.any()):
            break
        norm = block.mlp.down_proj.weight[:, unit].float().norm()
        if float(norm) == 0:
            continue
        base = mid[:, -1, unit]
        scalar = t.where(base >= 0, -1., 1.) * dose/norm
        best = [None]*BATCH
        seen = set()
        for factor in factors:
            clock()
            trial = t.where(pending, base.float()+scalar*factor/100, base).to(base.dtype)
            representation = tuple(trial.float().tolist())
            if representation in seen:
                continue
            seen.add(representation)
            edit[:, -1, unit] = trial
            actual = render(edit)
            error = ((actual.float()-clean.float()).norm(dim=1)-dose).abs()/dose.clamp_min(1e-12)
            for j in range(BATCH):
                rank = (float(error[j]), abs(factor-100), factor)
                if bool(pending[j]) and rank[0] <= .05 and (best[j] is None or rank < best[j]):
                    best[j] = rank
                    selected[j] = {'unit': unit, 'scale_percent': factor}
                    control[j] = actual[j]
        edit[:, -1, unit] = base
        for j, rank in enumerate(best):
            if rank is not None:
                pending[j] = False
    return control, selected


def make_branches(engine, block, post, mid, rows, pred, predictor, shuffled, clock):
    t = engine.t
    unit = panel.UNIT

    def render(middle):
        return (post+block.mlp.down_proj(middle))[:, -1].clone()

    base = render(mid)
    active = mid.clone()
    branches = {'clean': base}
    selected = {}
    for arm, columns in {
        'sham': (unit,), 'half': (unit,), 'zero': (unit,), 'rest': panel.FOUR[:3], 'four': panel.FOUR,
    }.items():
        active[:, -1, columns] = mid[:, -1, columns]
        if arm in ('zero', 'rest', 'four'):
            active[:, -1, columns] = 0
        elif arm == 'half':
            active[:, -1, unit] *= .5
        branches[arm] = render(active)
        active[:, -1, columns] = mid[:, -1, columns]
    branches['restored'] = render(active)
    branches['rotation'], selected['rotation'] = choose_rotation(base, branches['zero'],
                                                                  [r['case_id'] for r in rows])
    branches['matched_unit'], selected['matched_unit'] = choose_units(engine, block, mid, base, branches['zero'],
                                                                        render, predictor['matched_units'], clock)
    grid = predictor['grid']
    original = mid[:, -1, unit].float().tolist()
    for arm, values in {
        'predicted': [pred[r['case_id']]['A'] for r in rows],
        'grid_truth': original,
        'constant': [predictor['constant']]*BATCH,
        'lexical': [pred[r['case_id']]['lexical'] for r in rows],
        'shuffled': [pred[shuffled[r['case_id']]]['A'] for r in rows],
    }.items():
        active[:, -1, unit] = t.tensor([nearest(v, grid) for v in values], device='cuda', dtype=mid.dtype)
        branches[arm] = render(active)
    return branches, selected


def shuffle_controls(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['frame'], row['case'], row['stratum']), []).append(row['case_id'])
    rng = np.random.default_rng(1626903)
    out = {}
    for key in sorted(groups):
        ids = sorted(groups[key])
        perm = [ids[i] for i in rng.permutation(len(ids))]
        for key, value in zip(perm, perm[1:]+perm[:1], strict=True):
            out[key] = value
    return out


def run_batch(engine, rows, stage, pred, predictor, shuffled, clock, old_scores=None):
    x, attention, pos, caches, real, lengths = prepare(engine, rows, clock)
    with engine.block(39) as block:
        post, mid, gu = unit_forward(engine, block, x, attention, pos, caches)
        clean = (post+block.mlp.down_proj(mid))[:, -1].clone()
        clean_logits = engine.logits(clean)
        selected = None
        if stage == 'native':
            branches, selected = make_branches(engine, block, post, mid, rows, pred, predictor, shuffled, clock)
            if not bits_equal(branches['clean'], clean):
                raise ValueError('B39 clean forward changed')
            logits = {arm: engine.logits(values) for arm, values in branches.items()}
            for arm in ('restored', 'sham'):
                if not (bits_equal(branches[arm], clean) and bits_equal(logits[arm], clean_logits)):
                    raise ValueError('original BF16 restore or sham did not recover logits')
        else:
            branches, logits = {'clean': clean}, {'clean': clean_logits}
    values = rendered_np(gu)
    tensors = {'native_g_h_u_a': values, **{'logits_'+key: rendered_np(v) for key, v in logits.items()},
               **{'residual_'+key: rendered_np(v) for key, v in branches.items()}}
    if old_scores is not None:
        with np.load(old_scores, allow_pickle=False) as archived:
            for field in ('logits_clean', 'residual_clean', 'native_g_h_u_a'):
                if not np.array_equal(tensors[field].view(np.uint32), archived[field].view(np.uint32)):
                    raise ValueError('intervention baseline differs from frozen natural capture')
    generations = {arm: greedy(engine, logits[arm], caches, real, lengths, clock)
                   for arm in GENERATION_ARMS if arm in logits}
    records = []
    for j, row in enumerate(rows):
        record = {key: row[key] for key in ('case_id', 'case', 'input_sha256', 'gold')}
        record.update(zip(('G', 'H', 'U', 'A'), map(float, values[j]), strict=True))
        if stage == 'natural':
            record.update(generations['clean'][j], forecast=pred[row['case_id']])
        else:
            record.update(selected={arm: result[j] for arm, result in selected.items()},
                          generations={arm: answers[j] for arm, answers in generations.items()})
        records.append(record)
    return records, tensors


def validate_approval(directory, split, stage, approval):
    if approval is None:
        raise PermissionError('model forward requires a separate approval and archive preflight')
    permit = panel.read(approval)
    freeze_sha = panel.file_sha(directory/'freeze.json')
    if (permit.get('action') != 'execute-U16269' or permit.get('split') != split
            or permit.get('stage') != stage or permit.get('freeze_sha256') != freeze_sha
            or not permit.get('researcher_approval') or not permit.get('preflight_id')
            or not permit.get('server_run_id') or type(permit.get('max_seconds')) is not int
            or permit['max_seconds'] <= 0):
        raise PermissionError('approval must bind this freeze, split, stage, run, and budget')
    return permit


def run(directory, split, stage, approval, release):
    started = time.monotonic()
    marker = panel.verified_manifest(directory)
    freeze_sha = panel.file_sha(directory/'freeze.json')
    permit = validate_approval(directory, split, stage, approval)
    rows = panel.panel_for_read(directory, split, release)
    work = panel.check_write(directory/f'{split}-run', 6*2**30, operation='U16269 采集')
    if stage == 'native':
        natural, done = panel.read(work/'natural-score.json'), work/'natural-done.json'
        if (not natural['natural']['passed'] or natural['split'] != split
                or natural['freeze_sha256'] != freeze_sha or natural['natural_sha256'] != panel.file_sha(done)):
            raise PermissionError('interventions require the matching passed natural score')
        natural_chunks = {chunk['index']: chunk for chunk in panel.read(done)['chunks']}
    else:
        natural_chunks = {}
    done_path = work/f'{stage}-done.json'
    progress = work/f'{stage}-progress.json'
    if done_path.exists():
        raise FileExistsError('stage has a completed manifest')

    def clock():
        if time.monotonic()-started > permit['max_seconds']:
            raise TimeoutError('approved time budget reached; committed chunks remain available')

    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 is required')
    if snapshot(panel.MODEL) != panel.SNAPSHOT:
        raise ValueError('weight snapshot changed before execution')
    predictor = panel.read(directory/'predictor.json')
    pred = forecasts(rows, predictor, marker['answers'])
    shuffle = shuffle_controls(rows)
    work.mkdir(parents=True, exist_ok=True)
    binding = dict(stage=stage, split=split, freeze_sha256=freeze_sha,
                   approval_sha256=panel.file_sha(approval), server_run_id=permit['server_run_id'])
    entry = work/f'{stage}-binding.json'
    if entry.exists():
        if panel.read(entry) != binding:
            raise PermissionError('stage resume requires the original binding')
    else:
        panel.atomic(entry, panel.canonical(binding))
    chunks = []
    with GpuLease(), torch.inference_mode():
        engine = bounded_engine(Engine)()
        try:
            for index, start in enumerate(range(0, len(rows), BATCH)):
                clock()
                panel.check_write(work, 100*2**20, operation='U16269 分批采集')
                save = work/f'{stage}-{index:04d}'
                record_path, array_path, commit = (save.with_suffix(suffix) for suffix in ('.json', '.npz', '.sha.json'))
                if commit.exists():
                    record = panel.read(commit)
                    if (record['index'] != index or record['records'] != panel.file_sha(record_path)
                            or record['scores'] != panel.file_sha(array_path)):
                        raise ValueError('committed chunk was changed')
                else:
                    old = work/f'natural-{index:04d}.npz' if stage == 'native' else None
                    if old is not None and panel.file_sha(old) != natural_chunks[index]['scores']:
                        raise ValueError('capture checksum mismatch')
                    batch, arrays = run_batch(engine, rows[start:start+BATCH], stage, pred, predictor, shuffle, clock, old)
                    buffer = io.BytesIO()
                    np.savez_compressed(buffer, **arrays)
                    panel.atomic(array_path, buffer.getvalue())
                    panel.atomic(record_path, panel.canonical(batch))
                    record = dict(index=index, records=panel.file_sha(record_path), scores=panel.file_sha(array_path))
                    panel.atomic(commit, panel.canonical(record))
                chunks.append(record)
                used = time.monotonic()-started
                completed = start+BATCH
                cuda = torch.cuda.memory_allocated()
                current = dict(stage=stage, completed=completed, total=len(rows), seconds=used,
                               eta_seconds=used*(len(rows)-completed)/completed, cuda_allocated_bytes=cuda)
                print(panel.canonical(current).decode().strip(), flush=True)
                panel.atomic(progress, panel.canonical(current))
        finally:
            engine.close()
    panel.atomic(done_path, panel.canonical(binding | {'chunks': chunks}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('natural', 'native'))
    cli.add_argument('--directory', type=Path, default=panel.OUT)
    cli.add_argument('--split', choices=panel.SPLITS, default='confirm')
    cli.add_argument('--approval', type=Path)
    cli.add_argument('--release', type=Path)
    args = cli.parse_args()
    run(args.directory, args.split, args.stage, args.approval, args.release)
