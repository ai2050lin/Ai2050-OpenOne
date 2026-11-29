"""Capture the approved C022 successor's native values from the original BF16 model."""

from functools import partial
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from c022_b20_residual_preflight import OUTPUT
from c022_bounded_bf16_reader import bounded_engine
from c022_lockbox_native import TARGET_UNIT
from deploy.storage_policy import check_write
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from run_c022_lockbox_capture_worker import shared_memory, text_features
from shared.dist_protocol.test_archive import digest, file_sha
from verify_c022_center_online import ROOT


CHECKPOINTS = (20, 28, 36, 38)
WIDTH = 5120
UNITS = 17408


def host_commit():
    import ctypes
    from ctypes import wintypes

    class PerformanceInfo(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD)] + [(key, ctypes.c_size_t) for key in (
            'commit_total', 'commit_limit', 'commit_peak', 'physical_total', 'physical_available',
            'cache', 'kernel_total', 'kernel_paged', 'kernel_nonpaged', 'page_size')] + [
            (key, wintypes.DWORD) for key in ('handles', 'processes', 'threads')]

    perf = PerformanceInfo()
    perf.size = ctypes.sizeof(perf)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(perf), perf.size):
        raise OSError('could not read host commit headroom')
    return {'physical_available_bytes': int(perf.physical_available*perf.page_size),
            'commit_total_bytes': int(perf.commit_total*perf.page_size),
            'commit_limit_bytes': int(perf.commit_limit*perf.page_size),
            'commit_peak_bytes': int(perf.commit_peak*perf.page_size)}


def check_host():
    measurement = host_commit()
    free = measurement['commit_limit_bytes'] - measurement['commit_total_bytes']
    if free < 2**30 or measurement['physical_available_bytes'] < 512*2**20:
        raise RuntimeError('host memory headroom too small to safely launch bounded BF16 loading')
    return measurement


def as_bits(value, torch):
    if value.dtype != torch.bfloat16:
        raise ValueError('native readout is not BF16')
    return value.detach().contiguous().view(torch.uint16).cpu().numpy().copy()


def capture(engine, rows, report, first, match_layer=38, *, paired_projections=False):
    torch = engine.t
    linear = torch.nn.functional.linear
    checkpoints = CHECKPOINTS if match_layer == 38 else (28, 38)
    tokens = []
    for row in rows:
        ids = engine.tok.apply_chat_template([{'role': 'user', 'content': row['text']}], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False, return_dict=False)
        if (digest(ids) != row['input_ids_sha256'] or len(ids) != row['n_tokens']
                or len(ids) - 1 != row['position'] or ids[-1] != row['last_input_token_id']):
            raise ValueError('approved prompt disagrees with the actual model tokenizer')
        tokens.append(ids)
    pads = [80 - len(ids) for ids in tokens]
    ids = torch.as_tensor([[engine.tok.pad_token_id]*pad + sequence for pad, sequence in zip(pads, tokens)], device='cuda')
    j = torch.arange(80, device='cuda')
    visible = j[None] >= torch.as_tensor(pads, device='cuda')[:, None]
    mask = visible[:, None, None, :] & (j[None, :] <= j[:, None])[None, None]
    pos = (visible.cumsum(-1) - 1).masked_fill(~visible, 1)
    hidden = engine.decoder.embed_tokens(ids)
    states = {}
    for i in range(40):
        with engine.block(i) as block:
            q, k, v = engine.qkv(block, hidden, engine.rope(hidden, pos))
            attention = engine.attention(block, q, k, v, mask)
            if i < 39:
                hidden = engine.residual(block, hidden, attention)
                if i in checkpoints:
                    states[i] = hidden[:, -1].clone()
            else:
                mlp = block.mlp
                native = {}

                def retain_norm(_module, inputs, output):
                    native['after_attention'] = inputs[0][:, -1].clone()
                    native['full_norm'] = output

                def retain_g(_module, _inputs, output):
                    native['g'] = output[:, -1, TARGET_UNIT].clone()

                def retain_u(_module, _inputs, output):
                    native['u'] = output[:, -1, TARGET_UNIT].clone()

                def retain_mid(_module, inputs):
                    native['a'] = inputs[0][:, -1].clone()

                hooks = [block.post_attention_layernorm.register_forward_hook(retain_norm),
                         mlp.gate_proj.register_forward_hook(retain_g), mlp.up_proj.register_forward_hook(retain_u),
                         mlp.down_proj.register_forward_pre_hook(retain_mid)]
                try:
                    engine.residual(block, hidden, attention)
                finally:
                    for hook in hooks:
                        hook.remove()
                g, u = mlp.gate_proj.weight, mlp.up_proj.weight
                if tuple(g.shape) != (UNITS, WIDTH) or u.shape != g.shape:
                    raise ValueError('unexpected G/U native dimensions')
                native_gu = torch.stack((native['g'], native['u']), dim=1)
                n = native['full_norm']
                rebuilt = torch.stack(tuple(linear(n, w)[:, -1, TARGET_UNIT].clone() for w in (g, u)), dim=1)
                y = native['a'][:, TARGET_UNIT]
                replay_y = mlp.act_fn(native['g']) * native['u']
                n_last = n[:, -1]
                target_weights = torch.stack((g[TARGET_UNIT], u[TARGET_UNIT]))
                geometry = {}
                if first:
                    gf, uf = g.float(), u.float()
                    gn, un = gf.norm(dim=1), uf.norm(dim=1)
                    cosine = (gf * uf).sum(dim=1) / (gn*un)
                    geometry = {'g_norm': gn.cpu().numpy(), 'u_norm': un.cpu().numpy(), 'cosine': cosine.cpu().numpy(),
                                'target_weights_bf16': as_bits(target_weights, torch),
                                'normalization_bf16': as_bits(block.post_attention_layernorm.weight, torch),
                                'normalization_eps': np.array(block.post_attention_layernorm.variance_epsilon)}
                    del gf, uf
                # The target and its matched rows use the same full BF16 operations.
                normalized = block.post_attention_layernorm(states[match_layer])
                gp, up = linear(normalized, g), linear(normalized, u)
                product = mlp.act_fn(gp) * up
                if match_layer == 38:
                    earlier = torch.stack([linear(block.post_attention_layernorm(states[j]), target_weights)
                                           for j in CHECKPOINTS[:-1]], dim=1)
                    earlier_product = mlp.act_fn(earlier[:, :, 0]) * earlier[:, :, 1]
                else:
                    norm_late = block.post_attention_layernorm(states[38])
                    if paired_projections:
                        late_g, late_u = linear(norm_late, g), linear(norm_late, u)
                    else:
                        late_g = linear(norm_late, g)[:, TARGET_UNIT].clone()
                        late_u = linear(norm_late, u)[:, TARGET_UNIT].clone()
                    late_product = mlp.act_fn(late_g) * late_u
        if i in (0, 9, 19, 29, 39):
            report(i)
    native_data = {f'b{i}_last_bf16': as_bits(states[i], torch) for i in checkpoints}
    native_data.update(b39_post_attention_bf16=as_bits(native['after_attention'], torch),
                       b39_norm_bf16=as_bits(n_last, torch), b39_gu_bf16=as_bits(native_gu, torch),
                       b39_gu_recomputed_bf16=as_bits(rebuilt, torch),
                       b39_product_recomputed_bf16=as_bits(replay_y, torch),
                       case_ids=np.asarray([r['item_id'] for r in rows]))
    derived = {f'b{match_layer}_g_bf16': as_bits(gp, torch), f'b{match_layer}_u_bf16': as_bits(up, torch),
               f'b{match_layer}_product_bf16': as_bits(product, torch)}
    if match_layer == 38:
        native_data['b39_middle_bf16'] = as_bits(native['a'], torch)
        derived.update(earlier_gu_bf16=as_bits(earlier, torch), earlier_product_bf16=as_bits(earlier_product, torch))
    else:
        native_data['b39_target_bf16'] = as_bits(y, torch)
        derived.update(b38_g_bf16=as_bits(late_g, torch), b38_u_bf16=as_bits(late_u, torch),
                       b38_product_bf16=as_bits(late_product, torch))
    return native_data, derived, geometry


def run(directory, execution_root=None, match_layer=38, *, paired_projections=False):
    start = time.monotonic()
    directory = directory.resolve(strict=True)
    root = execution_root or OUTPUT / 'successor-execution'
    assert directory.is_relative_to(root.resolve(strict=True))
    plan, permit, protocol = (read(directory / name) for name in ('registration.json', 'run-permit.json', 'protocol.json'))
    assert plan['state'] == 'running' and plan['id'] == permit['run_id'] and plan['plan_sha'] == digest(protocol)
    assert file_sha(directory / 'questions.json') == protocol['acquisition']['inputs_sha256']
    assert file_sha(Path(__file__)) == permit['capture_sha256']
    assert match_layer in (28, 38) and match_layer == permit.get('match_layer', 38)
    assert paired_projections == permit.get('paired_projections', False)
    items = read(directory / 'questions.json')
    total = len(items)
    expected = permit['expected_questions'] if paired_projections else permit['expected_families']
    assert total == expected and all(r['split'] == permit['stage'] for r in items)
    if paired_projections:
        assert match_layer == 28 and len({r['family_id'] for r in items}) * 2 == total
    start_index = permit.get('start_index', 0)
    assert start_index in (0, 8)
    records = read(directory / 'captured-cases.json') if start_index else []
    assert [row['case_id'] for row in records] == [q['item_id'] for q in items[:start_index]]
    print(f'{permit["stage"]} {start_index}/{total} · CUDA 初始化 · 限时 {permit["seconds"]}s', flush=True)
    import torch
    import safetensors
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native CUDA BF16 unavailable')
    sys.path.insert(0, str(ROOT / 'tests/glm5'))
    from kv_bf_q14 import Engine

    loader = bounded_engine(Engine) if permit.get('bounded_reader') else Engine
    if permit.get('bounded_reader'):
        check_host()
    with torch.inference_mode(), patch.object(safetensors, 'safe_open', partial(safetensors.safe_open, backend='pread')):
        engine = loader()
        try:
            assert engine.width == WIDTH and len(engine.layers) == 40 and engine.folder.resolve() == Path(permit['model_path'])
            print(f'{permit["stage"]} {start_index}/{total} · Qwen3-14B BF16 已完成初始化', flush=True)
            for batch_number, first in enumerate(range(start_index, total, 8), start_index//8):
                check_write(directory, 40*2**20, operation='96 属逐批原场采集')
                if permit.get('bounded_reader'):
                    memory = check_host()
                    available = memory['physical_available_bytes'] / 2**20
                    commit_free = (memory['commit_limit_bytes'] - memory['commit_total_bytes']) / 2**20
                    print(f'{permit["stage"]} {first}/{total} · 主存可用 {available:.0f} MiB · 提交余量 {commit_free:.0f} MiB', flush=True)
                rows = items[first:first + 8]

                def progress(layer):
                    seconds = time.monotonic() - start
                    free, capacity = torch.cuda.mem_get_info()
                    measured = first - start_index + len(rows) * ((layer + 1)/40)
                    eta = seconds*((total-start_index)/measured - 1) if layer != 0 or first > start_index else None
                    if eta is not None:
                        eta = f'{eta:.1f}s'
                    print(f'{permit["stage"]} {first}/{total} B{layer} · {seconds:.1f}s · 剩余 {eta} · '
                          f'显存 {(capacity-free)/2**20:.0f} MiB · 共享 {shared_memory()} MiB', flush=True)

                native, projections, geometry = capture(engine, rows, progress, first == start_index, match_layer=match_layer,
                                                        paired_projections=paired_projections)
                if geometry and start_index:
                    with np.load(directory / 'weight-geometry.npz', allow_pickle=False) as previous:
                        if not all(np.array_equal(previous[k], v) for k, v in geometry.items()):
                            raise ValueError('bounded-read weight geometry differs from the original archived batch')
                    save(directory / 'weight-geometry-continuity.json', {'exact': True, 'keys': sorted(geometry)})
                np.savez(directory / f'native-{batch_number:02d}.npz', **native)
                np.savez(directory / f'projections-{batch_number:02d}.npz', **projections)
                if geometry and not start_index:
                    np.savez(directory / 'weight-geometry.npz', **geometry)
                records.extend({'case_id': row['item_id'], 'family_id': row['family_id'], 'frame': row['frame'],
                                'position': row['position'], 'input_token_id': row['last_input_token_id'],
                                'input_ids_sha256': row['input_ids_sha256'], 'text_features': text_features(row),
                                'native_batch': batch_number, 'row': k} for k, row in enumerate(rows))
                save(directory / 'captured-cases.json', records)
                print(f'{permit["stage"]} {len(records)}/{total} · 原场与投影已写盘', flush=True)
        finally:
            engine.close()
    save(directory / 'capture-complete.json', {'n': total, 'retained_from_previous': start_index,
         'new_native_families': total - start_index, 'seconds': time.monotonic() - start})


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--b28', action='store_true')
    args = parser.parse_args()
    if args.b28:
        from c022_b28_b38_preflight import OUTPUT as B28_OUTPUT

        run(args.directory, execution_root=B28_OUTPUT / 'independent-execution', match_layer=28)
    else:
        run(args.directory)
