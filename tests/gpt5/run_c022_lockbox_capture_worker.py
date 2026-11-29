"""Run a single deadline-bound C022 CUDA stage from its authenticated registration."""

import argparse
from functools import partial
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from preflight_c022_lockbox_v3 import APPROVAL_SHA, EXECUTION, ROOT, approved_plan
from c022_lockbox_native import TARGET_UNIT, calibrate, colour_target, matched_units, native_fields, ridge
from deploy.test_archive_client import save
from run_c022_discovery_online import read
from shared.dist_protocol.test_archive import digest, file_sha


def bf16_words(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def shared_memory():
    query = ('(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | '
             f'Where-Object Name -Like "pid_{os.getpid()}_*" | Measure-Object SharedUsage -Sum).Sum')
    try:
        value = subprocess.check_output(['powershell', '-NoProfile', '-Command', query],
                                        text=True, timeout=6).strip()
        return round(float(value) / 2**20, 1) if value else 'unavailable'
    except (ValueError, OSError, subprocess.SubprocessError):
        return 'unavailable'


def text_features(item):
    genus, epithet = item['taxon'].split()[:2]
    return [item['n_tokens'], len(re.findall('[A-Za-z]', genus)), len(re.findall('[A-Za-z]', epithet))]


def truth_row(lane, row, raw, offset, references, palette, units):
    result = {'case_id': row['item_id'], 'item_id': row['item_id'], 'family_id': row['family_id'],
              'text_sha256': digest(row['text']), 'token_count': row['n_tokens'],
              'last_input_token_id': row['last_input_token_id'], 'position': row['n_tokens'] - 1,
              'input_ids_sha256': row['input_ids_sha256'], 'gate_passed': True,
              'features': {'token_length': row['n_tokens'], 'b20_last_input_rms': float(raw['b20_rms'][offset])},
              'text_features': text_features(row)}
    if lane == 'goodfire':
        bits = raw['b39_activation_bf16'][offset]
        column = units.index(TARGET_UNIT) if units else TARGET_UNIT
        result.update(truth=float(bf16_words(bits)[column]), target_bf16_bits=int(bits[column]))
        if units:
            result['control_inputs'] = dict(zip(map(str, units), bf16_words(bits).tolist(), strict=True))
    else:
        accepted = references[row['item_id']]['acceptable_colour_words']
        result.update(colour_target(bf16_words(raw['first_logits_bf16'][offset]), accepted, palette))
        result['failed_behavior'] = not result['colour_correct']
        result['reference_classes'] = accepted
    return result


def score_discovery(lane, rows, all_fields):
    response = {'discovery_gate_passed': False, 'rows': len(rows)}
    if lane == 'colour-memory':
        response['colour_correct'] = sum(row['colour_correct'] for row in rows)
    x = np.array([[row['features'][key] for key in ('token_length', 'b20_last_input_rms')]
                  for row in rows], dtype=np.float64)
    text = np.array([row['text_features'] for row in rows], dtype=np.float64)
    y = np.array([row['truth'] for row in rows], dtype=np.float64)
    case_ids = [row['family_id'] for row in rows]
    activity = None
    if lane == 'goodfire':
        activity = np.concatenate([bf16_words(batch['b39_activation_bf16']) for batch in all_fields]).astype(np.float64)

    fold_records = []
    try:
        for i, case in enumerate(rows):
            train = np.arange(len(rows)) != i
            fold = {'case_id': case['case_id'], 'truth': float(y[i]), 'predictions': {'constant': float(y[train].mean())}}
            for name, features in (('program', x), ('token_length', x[:, :1]), ('text_position', text)):
                weights, bias = ridge(features[train], y[train])
                fold['predictions'][name] = float(features[i] @ weights + bias)
            if activity is not None:
                fold['matched_units'] = matched_units(activity[train], case['family_id'])
                for j, unit in enumerate(fold['matched_units'], 1):
                    features = activity[:, unit:unit + 1]
                    weights, bias = ridge(features[train], y[train])
                    fold['predictions'][f'matched_{j:02d}'] = float(features[i] @ weights + bias)
            fold_records.append(fold)
        response.update(calibrate(lane, case_ids, y, x, text, activity))
        if not response['discovery_gate_passed']:
            response['reason'] = 'frozen discovery prediction or behaviour gate failed'
    except ValueError as exc:
        response['reason'] = str(exc)
    response['folds'] = fold_records
    return response


def run(directory):
    start = time.monotonic()
    directory = directory.resolve(strict=True)
    if not directory.is_relative_to(EXECUTION.resolve(strict=True)):
        raise ValueError('capture path must be the registered C022 execution directory')
    permit = read(directory / 'run-permit.json')
    approval = approved_plan()
    registration = read(directory / 'registration.json')
    protocol = read(directory / 'protocol.json')
    if (permit['approval_sha256'] != APPROVAL_SHA or registration['state'] != 'running'
            or registration['id'] != permit['run_id'] or registration['plan_sha'] != digest(protocol)
            or file_sha(directory / 'questions.json') != permit['questions_sha256']):
        raise ValueError('official C022 run registration, approval or questions do not match')
    lane, stage = permit['lane'], permit['stage']
    expected = approval['lanes'][lane]['discovery_n' if stage == 'a' else 'lockbox_n']
    items = read(directory / 'questions.json')
    if len(items) != expected or len({p['family_id'] for p in items}) != expected:
        raise ValueError('capture differs from the sanctioned independent families')
    print(f'{lane}/{stage} · 0/{expected} · 初始化 · 合计预算 {permit["budget_seconds"]}s', flush=True)
    checked = Path(permit['model_path'])
    from deploy.storage_policy import check_write
    check_write(directory, 120*2**20, operation='C022 CUDA stage')
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 is unavailable')
    sys.path.insert(0, str(ROOT / 'tests/glm5'))
    import safetensors
    from kv_bf_q14 import Engine
    if file_sha(checked / 'tokenizer.json') != approval['tokenizer_sha256']:
        raise ValueError('local tokenizer identity changed since registration')
    print(f'{lane}/{stage} · 打开原生 BF16 权重，沿用已验收的 pread 文件读取', flush=True)
    # Store the same read-only loader in the original Engine as the prior production C022 runner.
    with patch.object(safetensors, 'safe_open', partial(safetensors.safe_open, backend='pread')):
        engine = Engine()
    print(f'{lane}/{stage} · 模型初始化完成 · 原生采集 0/{expected}', flush=True)
    rows, all_fields = [], []
    refs, palette = {}, {}
    if lane == 'colour-memory':
        refs = {r['item_id']: r for r in read(directory / 'scoring-references.json')}
        palette = read(directory / 'palette.json')
    units = None
    if stage == 'b' and lane == 'goodfire':
        units = [TARGET_UNIT] + read(directory / 'calibration.json')['matched_units']
    try:
        if engine.folder.resolve(strict=True) != checked or len(engine.layers) != 40:
            raise ValueError('the worker loaded a different model or architecture')
        for batch_number, first in enumerate(range(0, expected, 8)):
            check_write(directory, 12*2**20, operation='C022 CUDA batch storage')
            batch = items[first:first + 8]
            tokens = []
            for item in batch:
                ids = engine.tok.apply_chat_template([{'role': 'user', 'content': item['text']}], tokenize=True,
                                                     add_generation_prompt=True, enable_thinking=False, return_dict=False)
                if (digest(ids) != item['input_ids_sha256'] or len(ids) != item['n_tokens']
                        or ids[-1] != item['last_input_token_id']):
                    raise ValueError('model input differs from the frozen tokenizer result')
                tokens.append(ids)

            def progress(step, layer, count, _block_start, model):
                elapsed = time.monotonic() - start
                fraction = (first + len(batch)*layer/count) / expected
                free, total = model.t.cuda.mem_get_info()
                print(f'{step}/{stage} · {first}/{expected} · B{layer-1} · 已用 {elapsed:.1f}s · '
                      f'预计剩余 {elapsed*(1/fraction-1):.1f}s · 显存已用 {(total-free)/2**20:.0f} MiB · '
                      f'共享显存 {shared_memory()} MiB', flush=True)
            raw = native_fields(engine, tokens, lane=lane, goodfire_units=units, progress=progress)
            all_fields.append(raw)
            np.savez(directory / f'native-batch-{batch_number}.npz', **raw)
            rows.extend(truth_row(lane, row, raw, i, refs, palette, units) for i, row in enumerate(batch))
            save(directory / 'case_results.json', rows)
            print(f'{lane}/{stage} · {len(rows)}/{expected} · 批次原值已保存', flush=True)
    finally:
        engine.close()
    if stage == 'a':
        save(directory / 'conclusion.json', score_discovery(lane, rows, all_fields))
    save(directory / 'capture-complete.json', {'rows': len(rows), 'seconds': time.monotonic() - start})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    run(parser.parse_args().directory)
