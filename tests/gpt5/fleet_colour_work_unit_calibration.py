"""Compose the frozen discovery pilot with the exact BF16 control selector."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
import time
from functools import partial
from unittest.mock import patch

import numpy as np


class HybridSweep:
    def __init__(self, sweep, selector):
        self.sweep = sweep
        self.selector = selector
        self.original_rotation = sweep.rotate_at
        self.rows = []
        self.failed = []
        self.state = None
        self.early_index = 0

    def packs(self, original, *args, **kwargs):
        packs = original(*args, **kwargs)
        for pack in packs:
            for arm, cfg in pack['states'].items():
                cfg['fleet_slots'] = pack['slots']
                cfg['fleet_arm'] = arm
        return packs

    def late(self, original, m, layer, work, x, q, k, v, native_context, post):
        blocked, restored = original(m, layer, work, x, q, k, v, native_context, post)
        self.state = (work, layer.self_attn.layer_idx, blocked)
        self.early_index = 0
        return blocked, restored

    def choose(self, t, origin, blocked, rotated, arm, row, layer, position, boundary):
        bits = self.sweep.bf_bits(t, t.stack([origin, blocked, rotated]))
        key = [row['case_id'], arm, layer, position, boundary]
        seed = int.from_bytes(hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).digest()[:8], 'big')
        control = self.selector(*bits, seed=seed)
        self.rows.append({'case_id':row['case_id'], 'arm':arm, 'layer':layer, 'position':position, 'boundary':boundary,
                          'mode':control.mode, 'reflection_status':control.reflection_status,
                          'ratio':control.ratio, 'cosine':control.cosine, 'intended_cosine':control.intended_cosine})
        if control.endpoint is None:
            self.failed.append(bits)
            return origin
        return t.from_numpy(control.endpoint).view(t.bfloat16).to(origin.device)

    def rotation(self, t, origin, delta):
        rotated = self.original_rotation(t, origin, delta)
        work, layer, blocked = self.state
        arm = work['fleet_arm']
        if origin.ndim == 2:
            lane, row = work['fleet_slots'][self.early_index]
            self.early_index += 1
            replacement = (origin.float() + delta).to(origin.dtype)
            if not t.equal(replacement.float() - origin.float(), delta):
                raise ValueError('B20 重组端点与原位移不一致，需保留并重新核对执行器')
            picked = self.choose(t, origin[0], replacement[0], rotated[0], arm, row, 20, row['span'][-1], 'mlp_write')
            return picked[None]
        result = origin.clone()
        # Keep the physical operation within the unchanged query mask and layer.
        for lane, row in work['fleet_slots']:
            prefix = work['left'][lane]
            for pos in range(prefix + row['request_position'], origin.shape[1]):
                result[lane,pos] = self.choose(t, origin[lane,pos], blocked[lane,pos], rotated[lane,pos],
                                               arm, row, layer, pos-prefix, 'post_attention')
        return result


def calibrate(root, model_path, corpus, out):
    import torch
    import safetensors
    from deploy.storage_policy import checked_dir
    from object_colour_hybrid_control import select_control
    from object_colour_route_pilot_native import evaluate_calibration, load_inputs, persist_step
    import object_colour_route_pilot_sweep as sweep
    from object_colour_route_dose import widen
    from kv_bf_q14 import C, Engine

    if model_path != (root/'models/hf/Qwen3-14B').resolve():
        raise ValueError('复用原 8×80 布局的 Engine 需原本机模型路径')
    questions_path = root/corpus['open_questions_file']
    with questions_path.open(encoding='utf-8') as stream:
        questions = [json.loads(line) for line in stream]
    if [row['case_id'] for row in questions] != corpus['open_case_ids'] or len(questions) != 8:
        raise ValueError('冻结开放题范围不匹配')
    ids = {row['case_id'] for row in questions}
    if not set(corpus['sentinels']) <= ids or len(corpus['sentinels']) != 2:
        raise ValueError('哨兵超出原八题范围')
    # The original loader accepts only the archived, documented discovery batch
    # and exposes native fields to this sweep for the eight selected case IDs.
    old, original, states, baselines = load_inputs(questions)
    work_scratch = checked_dir(out.parent/'private-calibration', 1024*2**20, operation='颜色校准私有端点')
    env = {key:str(work_scratch) for key in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR')}
    started = time.monotonic()
    hybrid = HybridSweep(sweep, select_control)
    with patch.dict(os.environ, env), patch('safetensors.safe_open', partial(safetensors.safe_open, backend='pread')), torch.inference_mode():
        engine = Engine()
        try:
            if C.ROOT != root or not all(engine.tok.encode(q['actual_input'], add_special_tokens=False) == q['input_ids'] for q in questions):
                raise ValueError('原生引擎工作区或分词不匹配')
            wanted = {q['case_id']:q for q in questions}
            donors = {q['case_id']:torch.as_tensor(widen(states[q['donor']][1]),device='cuda',dtype=torch.bfloat16)
                      for q in questions}
            histories = {arm:{cid:[] for cid in original} for arm in sweep.CAL}
            with ExitStack() as hooks:
                hooks.enter_context(patch.object(sweep, 'make_packs', partial(hybrid.packs, sweep.make_packs)))
                hooks.enter_context(patch.object(sweep, 'write_with_late', partial(hybrid.late, sweep.write_with_late)))
                hooks.enter_context(patch.object(sweep, 'rotate_at', hybrid.rotation))
                vocab, checks, traces = sweep.sweep(engine, old, wanted, histories, 0, sweep.CAL, donors, states, calibration=True)
            # Original replay retains first-step fields and the two frozen continuations.
            persist_step(out/'reference-fields.npz', questions, vocab, traces)
            expected = {cid:row['generated_ids'] for cid,row in original.items()}
            sentinels = corpus['sentinels']
            actual = {cid:[int(widen(vocab[cid][sweep.BASE]).argmax())] for cid in sentinels}
            for step in range(1, max(len(expected[cid]) for cid in sentinels)):
                active = {cid:wanted[cid] for cid in sentinels if step < len(expected[cid])}
                next_vocab, _, _ = sweep.sweep(engine, old, active, {sweep.BASE:expected}, step,
                                                (sweep.BASE,), donors, states, sentinel=True)
                for cid in active:
                    actual[cid].append(int(widen(next_vocab[cid][sweep.BASE]).argmax()))
        finally:
            peak = torch.cuda.max_memory_allocated() / 2**30
            engine.close()
    sentinel_results = {cid:actual[cid] == expected[cid] for cid in sentinels}
    rows = evaluate_calibration(questions, vocab, checks, traces, baselines, sentinel_results)
    failed_by_case = Counter(row['case_id'] for row in hybrid.rows if row['mode'] == 'unmatched')
    for row in rows:
        row['unmatched_sites'] = failed_by_case[row['case']]
        row['passed'] &= row['unmatched_sites'] == 0
    with (out/'site-controls.jsonl').open('w',encoding='utf-8') as stream:
        for row in hybrid.rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    failures = np.asarray(hybrid.failed, dtype=np.uint16).reshape(-1,3,5120)
    np.savez_compressed(out/'failed-site-sample.npz', endpoints=failures[:32])
    local = work_scratch/'all-failed-sites.npz'
    np.savez_compressed(local, endpoints=failures)
    with local.open('rb') as stream:
        local_sha = hashlib.file_digest(stream,'sha256').hexdigest()
    with (out/'case_results.json').open('w',encoding='utf-8') as stream:
        json.dump({'cases':rows, 'sentinels':sentinel_results,'failure_count':len(failures),
                   'private_full_failure_sha256':local_sha},stream,ensure_ascii=False,allow_nan=False)
    print(f'颜色校准 8/8 · {time.monotonic()-started:.1f}s · CUDA 峰值 {peak:.2f} GiB',flush=True)
    return {'n_open':8,'cases_passing':sum(row['passed'] for row in rows), 'calibration_passed':all(row['passed'] for row in rows),
            'sentinels_passing':sum(sentinel_results.values()),'unmatched_sites':len(failures), 'joint_generation_steps':0}
