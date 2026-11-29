"""Native Qwen replay/calibration entry for the two approval packets."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def checked_source(root, name, expected):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or digest(path) != expected:
        raise ValueError('工作节点复算文件与冻结哈希不一致：' + name)
    return path


def validate_inputs(corpus, ref, design, root, permit, runner_path):
    for key in ('tm_id', 'case_family_id', 'split_id', 'model_id', 'model_snapshot_id', 'tokenizer_sha256',
                'precision', 'seed', 'required_artifacts', 'capture_tier'):
        if ref.get(key) != corpus[key]:
            raise ValueError('Work Unit 与模板冻结身份不一致：' + key)
    adapter = design['research_adapter']
    fingerprint = {'tm_id':design['tm_id'],'version':design['version'],'corpus':corpus,
                   'runner_sha256':digest(runner_path),'research_adapter':adapter}
    serialized = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False, separators=(',',':')).encode('utf-8')
    if (ref.get('template_design_sha') != design['design_sha']
            or hashlib.sha256(serialized).hexdigest() != design['design_sha']
            or ref.get('contract_sha256') != adapter['contract_sha256'] or ref.get('contract_id') != adapter['contract_id']):
        raise ValueError('Work Unit 合同哈希或模板哈希不一致')
    if corpus['split_id'] != 'discovery' or not ref.get('fleet_task_id') or ref.get('work_unit_id') != 'WU-' + ref['fleet_task_id']:
        raise ValueError('执行端只接收已领取的开放发现材料')
    if (permit.get('contract_sha256') != ref['contract_sha256'] or permit.get('state') != 'running'
            or permit.get('work_unit_id') != ref['work_unit_id'] or not permit.get('preflight_id')
            or not permit.get('run_id') or not re.fullmatch(r'[a-f0-9]{64}', permit.get('plan_sha256', ''))):
        raise ValueError('缺少与本 Work Unit 绑定的正式查重、归档登记或批准后的运行许可')
    for name, expected in corpus['source_sha256'].items():
        checked_source(root, name, expected)


def goodfire(root, model_path, corpus, out):
    import numpy as np
    import torch
    from safetensors import safe_open

    folder = root / 'tests/gpt5/result/colour_word_communities_v1'
    target = corpus['open_case_ids'][0]
    needle = json.dumps(target, ensure_ascii=False).encode('utf-8')
    with (folder / 'case_results.jsonl').open('rb') as source:
        row = next(r for line in source if needle in line and (r := json.loads(line))['case_id'] == target)
    if row['split'] != 'discovery' or row['top_units'][:8] != corpus['native_units']:
        raise ValueError('只复算冻结的发现题与原地址')
    with np.load(folder / 'discovery-fields.npz', allow_pickle=False) as z:
        index = row['row']
        if z['ids'][index] != target:
            raise ValueError('B39 原场行身份不一致')
        units = corpus['native_units']
        bits = z['a'][index, units].copy()
        residual = z['y'][index].copy()
    def widen(v):
        return (v.astype(np.uint32) << 16).view(np.float32)

    model_index = read(model_path / 'model.safetensors.index.json')['weight_map']
    def param(name):
        with safe_open(model_path / model_index[name], framework='pt', device='cpu') as f:
            value = f.get_tensor(name)
        if value.dtype != torch.bfloat16:
            raise ValueError('原生权重必须为 BF16')
        return value.cuda()

    started = time.monotonic()
    with torch.inference_mode():
        y = torch.from_numpy(widen(residual)).cuda()
        gamma = param('model.norm.weight')
        rho = (y.square().mean() + read(model_path / 'config.json')['rms_norm_eps']).sqrt()
        norm = (y / rho).bfloat16() * gamma
        logits = (param('lm_head.weight') @ norm).float()
        target_id = int(row['top_id'])
        rank = int((logits > logits[target_id]).sum()) + 1
        finite = bool(torch.isfinite(logits).all())
        predicted_id = int(logits.argmax())
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
    result = {'case_id': target, 'position': row['position'], 'input_token': row['input_token'], 'layer':39,
              'units':units, 'activation_bf16':bits.tolist(), 'activation':widen(bits).tolist(),
              'logits_finite':finite, 'native_first_id':target_id,'readout_first_id':predicted_id, 'native_first_rank':rank,
              'tied_first_count':int((logits == logits.max()).sum()), 'source': 'B39 归档激活与残差的本地 CUDA 读出复算'}
    save(out/'case_results.json', [result])
    np.savez_compressed(out/'reference-fields.npz', residual_bf16=residual, activation_bf16=bits)
    print(f'Goodfire 1/1 · {time.monotonic()-started:.1f}s · CUDA 峰值 {peak_gib:.2f} GiB',flush=True)
    return {'calibration_passed': finite and rank == 1, 'matched_first': predicted_id == target_id, 'n_open':1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    corpus, design = read(bundle/'corpus.json'), read(bundle/'contract.json')
    ref = read(Path(os.environ['AI2050_RESEARCH_WORK_UNIT_PATH']))
    root = Path(os.environ['AI2050_FLEET_REVIEW_ROOT']).resolve(strict=True)
    permit = read(Path(os.environ['AI2050_FLEET_REVIEW_RUN_JSON']))
    validate_inputs(corpus, ref, design, root, permit, bundle/'runner.py')
    sys.path[:0] = [str(root), str(root/'tests/gpt5'), str(root/'tests/glm5')]
    from deploy.storage_policy import checked_dir
    out = checked_dir(args.out, corpus['peak_disk_bytes'], operation='双卡正式 Work Unit')
    with (out/'run-progress.log').open('x', encoding='utf-8', buffering=1) as log, redirect_stdout(log):
        result = execute(root, corpus, ref, out)
    save(out/'summary.json', {'status':'real', 'evidence_scope':corpus['evidence_scope'], 'run_id':permit['run_id'],
                              'work_unit_id':ref['work_unit_id'], 'case_family_id':ref['case_family_id'], **result})
    print(f'{ref["work_unit_id"]} 原生校准完成，详见 run-progress.log',flush=True)


def execute(root, corpus, ref, out):
    from shared.dist_protocol.natural_register_runner import snapshot
    import torch

    model_path = Path(os.environ['AI2050_RUNNER_MODEL']).resolve(strict=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    print(f'{ref["work_unit_id"]} 开始核对本地模型文件',flush=True)
    if not torch.cuda.is_available() or snapshot(model_path) != ref['model_snapshot_id'] or digest(model_path/'tokenizer.json') != ref['tokenizer_sha256']:
        raise ValueError('须使用冻结的本地 CUDA Qwen3 快照及 tokenizer')
    print(f'{ref["work_unit_id"]} 已核对身份，开始原生校准',flush=True)
    if corpus['lane'] == 'goodfire':
        return goodfire(root, model_path, corpus, out)
    from fleet_colour_work_unit_calibration import calibrate
    return calibrate(root, model_path, corpus, out)


if __name__ == '__main__':
    main()
