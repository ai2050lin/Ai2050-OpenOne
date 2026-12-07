"""Secondary B39 controls and individual G/U swaps. Requires a separate approval."""
import argparse
import io
from pathlib import Path
import time

import numpy as np

import b39_role_native as native
import b39_role_panel as panel


def open_natural_archives(work):
    observations = {}
    for chunk in panel.read(work/'natural-done.json')['chunks']:
        file = work/f'natural-{chunk["index"]:04d}.json'
        if panel.file_sha(file) != chunk['records']:
            raise ValueError('changed natural chunk')
        for rec in panel.read(file):
            observations[rec['case_id']] = rec
    return observations


def swap_pairs(rows):
    donors = {}
    for row in rows:
        base = f'{row["family"]}-{row["frame"]}-'
        donors[row['case_id']] = {
            role: base+other for role, cases in panel.PAIRS.items()
            if row['case'] in cases for other in cases if other != row['case']
        }
    return donors


def diagnose(engine, rows, donor_pairs, natural, predictor, clock, archived_path):
    t = engine.t
    x, attention, pos, cache, _, _ = native.prepare(engine, rows, clock)
    with engine.block(39) as block:
        post, mid, gu = native.unit_forward(engine, block, x, attention, pos, cache)

        def write(middle):
            return (post+block.mlp.down_proj(middle))[:, -1].clone()

        base = write(mid)
        clean_scores = native.rendered_np(engine.logits(base))
        with np.load(archived_path, allow_pickle=False) as original:
            if (clean_scores.tobytes() != original['logits_clean'].tobytes()
                    or native.rendered_np(gu).tobytes() != original['native_g_h_u_a'].tobytes()):
                raise ValueError('diagnostic does not reproduce the original clean capture')
        tensors = {'native_g_h_u_a': native.rendered_np(gu), 'logits_clean': clean_scores,
                   'residual_clean': native.rendered_np(base)}
        selection = [{} for _ in rows]
        i = panel.UNIT
        for role in panel.ROLES:
            members = [donor_pairs[row['case_id']].get(role) for row in rows]
            if not any(members):
                continue
            donor = t.tensor([[natural[key]['G'], natural[key]['U']] if key else
                              [float(gu[j, 0]), float(gu[j, 2])] for j, key in enumerate(members)],
                             device='cuda', dtype=mid.dtype)
            replace = t.as_tensor([bool(key) for key in members], device='cuda')
            g = block.mlp.act_fn(donor[:, 0])
            for name, new_a in {'G': g*gu[:, 2], 'U': gu[:, 1]*donor[:, 1], 'GU': g*donor[:, 1]}.items():
                edit = mid.clone()
                edit[:, -1, i] = t.where(replace, new_a, mid[:, -1, i])
                out = write(edit)
                key = f'donor_{role}_{name}'
                tensors['residual_'+key] = native.rendered_np(out)
                tensors['logits_'+key] = native.rendered_np(engine.logits(out))
                for j, source in enumerate(members):
                    if source is not None:
                        selection[j][key] = source
        for label, columns in {'rest': panel.FOUR[:3], 'four': panel.FOUR}.items():
            edit = mid.clone()
            edit[:, -1, columns] = 0
            joint = write(edit)
            rotation, picked_rotation = native.choose_rotation(
                base, joint, [f'{r["case_id"]}/{label}' for r in rows])
            unit, picked_unit = native.choose_units(engine, block, mid, base, joint, write,
                                                    predictor['matched_units'], clock)
            for arm, boundary in {label: joint, label+'_rotation': rotation, label+'_unit': unit}.items():
                tensors['residual_'+arm] = native.rendered_np(boundary)
                tensors['logits_'+arm] = native.rendered_np(engine.logits(boundary))
            for j in range(len(rows)):
                selection[j][label+'_rotation'] = picked_rotation[j]
                selection[j][label+'_unit'] = picked_unit[j]
        restored = write(mid)
        if not native.bits_equal(base, restored) or not native.bits_equal(engine.logits(restored), engine.logits(base)):
            raise ValueError('diagnostic restore failed')
    return dict(rows=[r['case_id'] for r in rows], choices=selection), tensors


def run(directory, split, approval, release):
    start = time.monotonic()
    panel.verified_manifest(directory)
    permit = native.validate_approval(directory, split, 'diagnostics', approval)
    rows = panel.panel_for_read(directory, split, release)
    work = directory/f'{split}-run'
    complete = work/'natural-done.json'
    natural_score = panel.read(work/'natural-score.json')
    if (not natural_score['natural']['passed'] or natural_score['natural_sha256'] != panel.file_sha(complete)
            or natural_score['split'] != split or natural_score['freeze_sha256'] != permit['freeze_sha256']):
        raise PermissionError('diagnostics require the completed passing natural stage')
    supplement = panel.read(directory/'diagnostics-freeze.json')
    if (supplement['source_sha256'] != panel.file_sha(Path(__file__))
            or supplement['material_freeze_sha256'] != permit['freeze_sha256']
            or permit.get('diagnostics_sha256') != panel.file_sha(directory/'diagnostics-freeze.json')):
        raise PermissionError('approval must also bind the secondary diagnostic implementation')
    if (work/'diagnostics-done.json').exists():
        raise FileExistsError('diagnostics have already been completed')

    def clock():
        if time.monotonic()-start > permit['max_seconds']:
            raise TimeoutError('approved diagnostic budget elapsed')

    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from shared.dist_protocol.natural_register_runner import snapshot

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or snapshot(panel.MODEL) != panel.SNAPSHOT:
        raise RuntimeError('the frozen CUDA BF16 snapshot is required')
    observations = open_natural_archives(work)
    if observations.keys() != {row['case_id'] for row in rows}:
        raise ValueError('missing or unexpected natural inputs')
    donors = swap_pairs(rows)
    predictor = panel.read(directory/'predictor.json')
    chunks = []
    with GpuLease(), torch.inference_mode():
        restore = bounded_engine(Engine)()
        try:
            for index, first in enumerate(range(0, len(rows), native.BATCH)):
                clock()
                panel.check_write(work, 100*2**20, operation='U16269 次要诊断')
                stem = work/f'diagnostics-{index:04d}'
                archive = work/f'natural-{index:04d}.npz'
                if panel.file_sha(archive) != panel.read(complete)['chunks'][index]['scores']:
                    raise ValueError('natural archive hash mismatch')
                metadata, result = diagnose(restore, rows[first:first+native.BATCH], donors, observations,
                                            predictor, clock, archive)
                metadata['approval_sha256'] = panel.file_sha(approval)
                data = io.BytesIO()
                np.savez_compressed(data, **result)
                files = {stem.with_suffix('.json'): panel.canonical(metadata), stem.with_suffix('.npz'): data.getvalue()}
                for file, payload in files.items():
                    panel.atomic(file, payload)
                chunks.append({file.name: panel.sha(payload) for file, payload in files.items()})
                total = first+native.BATCH
                elapsed = time.monotonic()-start
                print(f'diagnostics {total}/{len(rows)} elapsed={elapsed:.1f}s '
                      f'eta={elapsed*(len(rows)-total)/total:.1f}s '
                      f'cuda_allocated={torch.cuda.memory_allocated()}', flush=True)
        finally:
            restore.close()
    panel.atomic(work/'diagnostics-done.json', panel.canonical(dict(freeze_sha256=permit['freeze_sha256'],
                                                                  server_run_id=permit['server_run_id'],
                                                                  chunks=chunks)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--directory', type=Path, default=panel.OUT)
    cli.add_argument('--split', choices=panel.SPLITS, default='confirm')
    cli.add_argument('--approval', type=Path)
    cli.add_argument('--release', type=Path)
    args = cli.parse_args()
    run(args.directory, args.split, args.approval, args.release)
