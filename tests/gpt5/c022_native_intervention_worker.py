"""Execute the approved C022 branches through the original BF16 Qwen blocks."""

from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from c022_b20_successor_capture import WIDTH, as_bits, check_host
from c022_bounded_bf16_reader import bounded_engine
from c022_lockbox_native import TARGET_UNIT
from deploy.storage_policy import check_write
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from run_c022_lockbox_capture_worker import shared_memory
from shared.dist_protocol.test_archive import digest, file_sha
from verify_c022_center_online import ROOT


LAYERS = (28, 38)
FRAMES = ('museum', 'field')
ARMS = range(1, 21)
B28_TARGET = {2, 6, 8, 9, 10, 11, 12, 13, 14, 17, 19}
B38_TARGET = {4, 6, 11, 12, 13, 14, 18, 19}


def seed(*parts):
    return int.from_bytes(sha256(':'.join(map(str, ('C022-native', *parts))).encode()).digest()[:8], 'little') & (2**63-1)


def prepared(engine, rows):
    t = engine.t
    tokens = []
    for row in rows:
        ids = engine.tok.apply_chat_template([{'role': 'user', 'content': row['text']}], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False, return_dict=False)
        if (ids != row['input_ids'] or digest(ids) != row['input_ids_sha256'] or len(ids) != row['n_tokens']
                or len(ids)-1 != row['position'] or ids[-1] != row['last_input_token_id']):
            raise ValueError('live tokenizer disagrees with frozen prompt')
        tokens.append(ids)
    pads = [80-len(ids) for ids in tokens]
    x = t.as_tensor([[engine.tok.pad_token_id]*n+ids for n, ids in zip(pads, tokens, strict=True)], device='cuda')
    i = t.arange(80, device='cuda')
    valid = i[None] >= t.as_tensor(pads, device='cuda')[:, None]
    mask = valid[:, None, None, :] & (i[None, :] <= i[:, None])[None, None]
    pos = (valid.cumsum(-1)-1).masked_fill(~valid, 1)
    return engine.decoder.embed_tokens(x), mask, pos


def forward(engine, block, x, mask, pos):
    q, k, v = engine.qkv(block, x, engine.rope(x, pos))
    attn = engine.attention(block, q, k, v, mask)
    return engine.residual(block, x, attn)


def baseline(engine, rows, report, first):
    t = engine.t
    x, mask, pos = prepared(engine, rows)
    kept, weights = {}, {}

    def keep(key, value):
        kept[key] = value.detach().cpu().clone()

    for index in range(40):
        with engine.block(index) as block:
            handles = []
            if index in LAYERS:
                keep(f'x{index}_in', x[:, -1])
                handles = [block.self_attn.o_proj.register_forward_hook(lambda _m, _i, y: keep('o', y[:, -1])),
                           block.mlp.register_forward_hook(lambda _m, _i, y: keep('m', y[:, -1]))]
            if index == 39:
                mlp = block.mlp
                handles = [block.post_attention_layernorm.register_forward_pre_hook(lambda _m, i: keep('b39_post_attention', i[0][:, -1])),
                           block.post_attention_layernorm.register_forward_hook(lambda _m, _i, y: keep('b39_norm', y[:, -1])),
                           mlp.gate_proj.register_forward_hook(lambda _m, _i, y: keep('b39_g', y[:, -1, TARGET_UNIT])),
                           mlp.up_proj.register_forward_hook(lambda _m, _i, y: keep('b39_u', y[:, -1, TARGET_UNIT])),
                           mlp.down_proj.register_forward_pre_hook(lambda _m, i: keep('b39_mid', i[0][:, -1]))]
                if first:
                    weights = {'g_row': mlp.gate_proj.weight[TARGET_UNIT].cpu().clone(),
                               'u_row': mlp.up_proj.weight[TARGET_UNIT].cpu().clone(),
                               'gamma': block.post_attention_layernorm.weight.cpu().clone(),
                               'down_norms': t.linalg.vector_norm(mlp.down_proj.weight.float(), dim=0).cpu()}
            try:
                x = forward(engine, block, x, mask, pos)
            finally:
                for handle in handles:
                    handle.remove()
            if index in LAYERS:
                keep(f'x{index}_out', x[:, -1])
                kept[f'b{index}_attention_write'] = kept.pop('o')
                kept[f'b{index}_mlp_write'] = kept.pop('m')
                if index == 28:
                    keep('checkpoint28', x)
        if index in (0, 9, 19, 29, 39):
            report(index)
    keep('b39_out', x[:, -1])
    keep('logits', engine.logits(x[:, -1]))
    kept['mask'], kept['pos'] = mask.cpu(), pos.cpu()
    return kept, weights


def wire_tensor(value, t):
    if value.dtype == t.bfloat16:
        return as_bits(value, t)
    return value.detach().cpu().numpy().copy()


def projection(value, plane):
    return (value @ plane) @ plane.T


def measure_edit(base, edited, plane):
    import torch
    actual = edited.float()-base.float()
    norm = torch.linalg.vector_norm(actual, dim=1)
    project = torch.linalg.vector_norm(actual @ plane, dim=1)
    rms = torch.sqrt(torch.mean(edited.float().square(), dim=1))
    return actual, norm, project, rms


def orthogonal_control(base, wanted, plane, ids, purpose):
    import torch
    _, dose, _, rms = measure_edit(base, wanted, plane)
    tensors = []
    qualify = []
    for j, tag in enumerate(ids):
        generator = torch.Generator(device=base.device).manual_seed(seed(tag, purpose))
        options = torch.randn((16, base.shape[1]), device=base.device, generator=generator)
        options = options-projection(options, plane)
        options = options* (dose[j]/torch.linalg.vector_norm(options, dim=1))[:, None]
        changed = (base[j].float()+options).to(base.dtype)
        _, norm, leak, modified_rms = measure_edit(base[j:j+1], changed, plane)
        certified = ((norm-dose[j]).abs() <= .05*dose[j]) & (leak <= .05*dose[j]) & ((modified_rms-rms[j]).abs() <= .01*rms[j])
        indices = torch.nonzero(certified).flatten().tolist()
        tensors.append(changed[indices[0]] if indices else base[j])
        qualify.append(bool(indices))
    return torch.stack(tensors), np.array(qualify)


def local_delta(base, raw, plane, target_dose, *, cap_at_natural=True):
    import torch
    projected = projection(raw, plane)
    length = torch.linalg.vector_norm(projected, dim=1)
    scale = target_dose/length.clamp_min(1e-20)
    if cap_at_natural:
        scale = scale.clamp(max=1)
    return (base.float()+projected*scale[:, None]).to(base.dtype)


def matching_pool(batches, norms, t):
    all_mid = t.cat([native['b39_mid'].float() for native in batches])
    active = (all_mid.abs() >= 1).float().mean(dim=0)
    rms = all_mid.square().mean(dim=0).sqrt()
    keep = ((active-active[TARGET_UNIT]).abs() <= .10)
    for stat in (rms, norms):
        keep &= (stat >= .8*stat[TARGET_UNIT]) & (stat <= 1.25*stat[TARGET_UNIT])
    keep[TARGET_UNIT] = False
    indices = np.flatnonzero(keep.numpy()).tolist()
    return sorted(indices, key=lambda unit: seed('B39', unit))


def stage_checks(data, matched, t):
    keep = t.as_tensor(np.arange(1, 8, 2))
    same = lambda a, b: (a == b).flatten(1).all(dim=1).numpy().tolist()
    return {'noop_logits_exact': same(data['branch_logits'][0][keep], data['logits'][keep]),
            'noop_product_exact': same(data['branch_gu_p'][0][keep, 2:3], data['b39_mid'][keep, TARGET_UNIT:TARGET_UNIT+1]),
            'B38_rescue_exact': same(data['branch_residual'][9][keep], data['branch_residual'][1][keep]),
            'B39_rescue_exact': same(data['branch_residual'][13][keep], data['branch_residual'][5][keep]),
            'matched': matched.tolist()}


def edit_b39(engine, block, hidden, mask, pos, arm, base, donor, joint, controls):
    t = engine.t
    mlp = block.mlp
    q, k, v = engine.qkv(block, hidden, engine.rope(hidden, pos))
    attention = engine.attention(block, q, k, v, mask)
    residual = hidden+block.self_attn.o_proj(attention.reshape(*hidden.shape[:-1], engine.width).contiguous())
    normal = block.post_attention_layernorm(residual)
    g, u = mlp.gate_proj(normal), mlp.up_proj(normal)
    if arm == 11:
        g[:, -1, TARGET_UNIT] = base['g']
    if arm == 12:
        u[:, -1, TARGET_UNIT] = base['u']
    mid = mlp.act_fn(g)*u
    if arm in (13, 14, 17, 18):
        unedited = mid[:, -1, TARGET_UNIT].clone()
        mid[:, -1, TARGET_UNIT] = base['p']
        if arm == 14:
            mid[:, -1, TARGET_UNIT] = unedited
    if arm == 15:
        mid[:, -1, TARGET_UNIT] = donor
    if arm == 1:
        mid[:, -1, TARGET_UNIT] = mid[:, -1, TARGET_UNIT].clone()
    checked = [True]*len(hidden)
    chosen = [-1]*len(hidden)
    if arm in (16, 19):
        clean_mid = mid[:, -1].clone()
        unedited = joint[6 if arm == 19 else 1]['residual']
        reference = joint[13 if arm == 19 else 15]['residual']
        wanted = t.linalg.vector_norm(reference.float()-unedited.float(), dim=1)
        desired = base['p']-clean_mid[:, TARGET_UNIT] if arm == 19 else donor-clean_mid[:, TARGET_UNIT]
        weight = mlp.down_proj.weight
        cache = controls['norms'].to(residual.device)
        pending = wanted > 0
        checked = (~pending).tolist()
        no_edit = residual[:, -1]+mlp.down_proj(mid)[:, -1]
        for unit in controls['units'][:16]:
            if not pending.any().item():
                break
            original = clean_mid[:, unit]
            candidate = (original.float()+desired.float().sign()*wanted/cache[unit]).to(mid.dtype)
            candidate = t.where(pending, candidate, mid[:, -1, unit])
            mid[:, -1, unit] = candidate
            trial = residual[:, -1]+mlp.down_proj(mid)[:, -1]
            scale = t.linalg.vector_norm(trial.float()-no_edit.float(), dim=1)
            reference_rms = reference.float().square().mean(dim=1).sqrt()
            trial_rms = trial.float().square().mean(dim=1).sqrt()
            ok = pending & ((scale-wanted).abs() <= .05*wanted) & ((trial_rms-reference_rms).abs() <= .01*reference_rms)
            for j in t.nonzero(ok).flatten().tolist():
                checked[j], chosen[j] = True, unit
            mid[:, -1, unit] = t.where(pending & ~ok, original, candidate)
            pending &= ~ok
    final = residual+mlp.down_proj(mid)
    return {'gup': t.stack((g[:, -1, TARGET_UNIT], u[:, -1, TARGET_UNIT], mid[:, -1, TARGET_UNIT]), dim=1),
            'residual': final[:, -1].clone(), 'logits': engine.logits(final[:, -1]), 'match_B39': checked, 'control_unit': chosen}


def branch_group(engine, base, rows, keys, raw_by_genus, wrong, weights, controls, report):
    t = engine.t
    device = 'cuda'
    plane = t.linalg.qr(t.stack([weights[key].float()*weights['gamma'].float() for key in ('g_row','u_row')], 1))[0].to(device)
    # Keep branch batch shape identical to the corresponding clean eight-row batch.
    recipients = np.arange(1, 8, 2)
    mask, pos = (base[key].to(device) for key in ('mask', 'pos'))
    native = {key: val.to(device) for key, val in base.items() if key not in ('mask', 'pos', 'b39_mid', 'logits')}
    p = base['b39_mid'][:, TARGET_UNIT].to(device)
    donor_p = p[t.arange(8, device=device) ^ 1]
    raw = {l: native[f'b{l}_attention_write'].float()+native[f'b{l}_mlp_write'].float() for l in LAYERS}
    local = {l: raw[l][t.arange(8, device=device) ^ 1]-raw[l] for l in LAYERS}
    dose = t.stack([t.linalg.vector_norm(local[l] @ plane, dim=1) for l in LAYERS]).amin(dim=0)
    wrong_local = {}
    for l in LAYERS:
        wrong_local[l] = t.stack([raw_by_genus.get(wrong.get(key, key), raw_by_genus[key])[l].to(device) for key in keys])-raw[l]
    dose_rows = {}
    qualified = {}
    valid = {'same_length_wrong_genus_available': np.array([key in wrong and wrong[key] != key for key in keys])}
    states = {arm: native['checkpoint28'].clone() for arm in ARMS}

    def apply_local(layer, new):
        ref = new[:, -1].clone()
        edit = local_delta(ref, local[layer], plane, dose)
        ctrl, ok = orthogonal_control(ref, edit, plane, keys, f'B{layer}-local')
        wrong_edit = local_delta(ref, wrong_local[layer], plane, dose, cap_at_natural=False)
        _, detected, _, rr = measure_edit(ref, edit, plane)
        _, control_dose, leakage, cc = measure_edit(ref, ctrl, plane)
        _, wrong_dose, _, wr = measure_edit(ref, wrong_edit, plane)
        dose_rows[layer] = t.stack([detected, control_dose, leakage, rr, cc, wrong_dose, wr], dim=1)
        qualified[layer] = ok & (detected.cpu().numpy() > 0)
        return edit, ctrl, wrong_edit

    e28, c28, w28 = apply_local(28, states[1])
    for arm in ARMS:
        if arm in B28_TARGET:
            states[arm][:, -1] = e28
        elif arm in (3, 7):
            states[arm][:, -1] = c28
        elif arm == 20:
            states[arm][:, -1] = w28
        elif arm == 1:
            states[arm][:, -1] = states[arm][:, -1].clone()
    for index in range(29, 39):
        with engine.block(index) as block:
            for arm in ARMS:
                states[arm] = forward(engine, block, states[arm], mask, pos)
        if index == 38:
            e38, c38, w38 = apply_local(38, states[1])
            joint_doses, joint_wrong = [], []
            for arm in sorted(B38_TARGET | {5, 7, 20}):
                rows_here = states[arm][:, -1]
                original = rows_here.clone()
                if arm in B38_TARGET:
                    rows_here.copy_(local_delta(original, local[38], plane, dose))
                    if arm == 6:
                        joint_doses.append(measure_edit(original, rows_here, plane))
                elif arm == 5:
                    rows_here.copy_(c38)
                elif arm == 7:
                    wanted = local_delta(original, local[38], plane, dose)
                    ctrl, ok = orthogonal_control(original, wanted, plane, keys, 'B38-joint')
                    rows_here.copy_(ctrl)
                    valid['B38_joint_orthogonal_match'] = ok
                    joint_doses.append(measure_edit(original, rows_here, plane))
                else:
                    rows_here.copy_(local_delta(original, wrong_local[38], plane, dose, cap_at_natural=False))
                    joint_wrong.append(measure_edit(original, rows_here, plane))
            ref = states[2][:, -1].clone()
            clamped = (ref.float()+projection(native['x38_out'].float()-ref.float(), plane)).to(ref.dtype)
            sham, ok = orthogonal_control(ref, clamped, plane, keys, 'B38-clamp')
            clamp_edit, clamp_dose, _, _ = measure_edit(ref, clamped, plane)
            clamp_remainder = t.linalg.vector_norm((clamped.float()-native['x38_out'].float()) @ plane, dim=1)
            valid['B38_clamp_orthogonal_match'] = ok
            valid['B38_clamp_projected_remainder'] = ((clamp_remainder <= .05*clamp_dose) | (clamp_dose == 0)).cpu().numpy()
            states[8][:, -1] = clamped
            states[9][:, -1] = sham
            states[10][:, -1] = clamped
            states[10][:, -1] = ref
            states[1][:, -1] = states[1][:, -1].clone()
            traces = {'B28': dose_rows[28], 'B38': dose_rows[38], 'clamp_dose': clamp_dose,
                      'clamp_projection_remainder': clamp_remainder, 'clamp_delta': clamp_edit,
                      'B38_joint_target_dose': joint_doses[0][1], 'B38_joint_control_dose': joint_doses[1][1],
                      'B38_joint_wrong_dose': joint_wrong[0][1]}
            a, b = dose_rows[28][:, 0], dose_rows[38][:, 0]
            valid['B28_B38_single_dose_match'] = ((a-b).abs() <= .05*t.maximum(a, b)).cpu().numpy()
            valid['B28_orthogonal_match'] = qualified[28]
            valid['B38_orthogonal_match'] = qualified[38]
            for l in LAYERS:
                d, _, _, r, _, w, wr = dose_rows[l].T
                valid[f'B{l}_wrong_donor_match'] = (((d-w).abs() <= .05*d) & ((r-wr).abs() <= .01*r)).cpu().numpy()
            jt, jc, jw = (traces[key] for key in ('B38_joint_target_dose', 'B38_joint_control_dose', 'B38_joint_wrong_dose'))
            valid['B38_joint_dose_match'] = (((jt-jc).abs() <= .05*jt) & ((jt-jw).abs() <= .05*jt)).cpu().numpy()
        if index in (32, 38):
            report(index)
    with engine.block(39) as block:
        results = {}
        for arm in ARMS:
            results[arm] = edit_b39(engine, block, states.pop(arm), mask, pos, arm,
                         {'g': native['b39_g'], 'u': native['b39_u'], 'p': p}, donor_p, results, controls)
            if arm in (16, 19):
                valid[f'B39_output_control_{arm}'] = np.array(results[arm]['match_B39'])
    report(39)
    out = {name: t.stack([results[arm][key].cpu() for arm in ARMS]) for name, key in
           (('branch_gu_p','gup'), ('branch_residual','residual'), ('branch_logits','logits'))}
    out['B39_control_units'] = t.as_tensor([results[arm]['control_unit'] for arm in ARMS])
    out['B39_control_match'] = t.as_tensor([results[arm]['match_B39'] for arm in ARMS])
    out.update(traces)
    return out, valid, recipients


def run(directory):
    from draft_c022_genus_native_intervention import CONDITIONS

    permit, protocol, reg = (read(directory / name) for name in ('run-permit.json', 'protocol.json', 'registration.json'))
    if (reg['state'] != 'running' or reg['id'] != permit['run_id'] or reg['plan_sha'] != digest(protocol)
            or file_sha(Path(__file__)) != permit['worker_sha256']
            or file_sha(directory / 'questions.json') != protocol['acquisition']['inputs_sha256']
            or len(CONDITIONS) != len(ARMS)):
        raise ValueError('worker not bound to an approved run and material')
    start = time.monotonic()
    import torch
    import safetensors
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('native CUDA BF16 unavailable')
    sys.path.insert(0, str(ROOT / 'tests/glm5'))
    from kv_bf_q14 import Engine

    rows = read(directory / 'questions.json')
    if len(rows) != permit['genera']*2 or len(rows) % 8:
        raise ValueError('unexpected acquisition roster size')
    wrong = read(directory / 'wrong-genus.json')
    print(f'{permit["stage"]} 0/{len(rows)} · CUDA BF16 · 上限 {permit["seconds"]} 秒', flush=True)
    check_host()
    with torch.inference_mode(), patch.object(safetensors, 'safe_open', partial(safetensors.safe_open, backend='pread')):
        engine = bounded_engine(Engine)()
        try:
            if engine.width != WIDTH or len(engine.layers) != 40 or engine.folder.resolve() != Path(permit['model_path']):
                raise ValueError('model identity differs from permit')
            setup = time.monotonic() - start
            native_batches, weights = [], {}
            current = 0
            total = 2*len(rows)//8

            def progress(phase, completed, layer):
                elapsed = time.monotonic()-start
                free, capacity = torch.cuda.mem_get_info()
                remaining = (elapsed-setup)*max(0, total-completed)/max(completed, 1)
                print(f'{phase} {completed}/{total} 批 B{layer} · {elapsed:.1f}s · 预计余 {remaining:.1f}s · '
                      f'显存 {(capacity-free)/2**20:.0f} MiB · 共享 {shared_memory()} MiB', flush=True)

            for n in range(0, len(rows), 8):
                check_write(directory, 4*2**20, operation='C022 干净运行及原值')
                check_host()
                native, geometry = baseline(engine, rows[n:n+8], lambda l: progress('baseline', current, l), not n)
                weights.update(geometry)
                native_batches.append(native)
                kept = {key: wire_tensor(value, torch) for key, value in native.items() if key not in ('checkpoint28', 'mask', 'pos')}
                np.savez(directory / f'native-clean-{n//8:02d}.npz', **kept)
                current += 1
            supplied = directory / 'matched-units.json'
            unit_ids = read(supplied)['unit_ids'] if supplied.is_file() else matching_pool(native_batches, weights['down_norms'], torch)
            save(supplied, {'unit_ids': unit_ids, 'matching': 'calibration activity frequency, RMS and output column norms'})
            np.savez(directory / 'weight-geometry.npz', **{key: wire_tensor(value, torch) for key, value in weights.items()})
            raw_by_genus = {}
            for batch, native in enumerate(native_batches):
                for index in range(0, 8, 2):
                    key = rows[batch*8+index]['family_id']
                    raw_by_genus[key] = {l: native[f'b{l}_attention_write'][index].float()+native[f'b{l}_mlp_write'][index].float() for l in LAYERS}
            summaries = []
            for batch, native in enumerate(native_batches):
                check_write(directory, 32*2**20, operation='C022 原生干预逐批原值')
                check_host()
                cases = rows[batch*8:batch*8+8]
                keys = [r['family_id'] for r in cases]
                out, criteria, recipients = branch_group(engine, native, cases, keys, raw_by_genus, wrong, weights,
                       {'units': unit_ids, 'norms': weights['down_norms']},
                       lambda l: progress('branches', current, l))
                native.update(out)
                good = np.logical_and.reduce(list(criteria.values()))
                checks = stage_checks(native, good[recipients], torch)
                checks['dose_checks'] = {name: flags[recipients].tolist() for name, flags in criteria.items()}
                branch_arrays = {key: wire_tensor(value[:, recipients] if key.startswith(('branch_', 'B39_control')) else value[recipients], torch)
                                 for key, value in out.items()}
                np.savez(directory / f'native-edited-{batch:02d}.npz', **branch_arrays)
                summaries.append({'genera': keys[1::2], **checks})
                save(directory / 'captured-cases.json', summaries)
                current += 1
                progress('saved', current, 39)
        finally:
            engine.close()
    save(directory / 'capture-complete.json', {'paired_genera': len(rows)//2, 'seconds': time.monotonic()-start, 'startup_seconds': setup})


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(strict=True))
