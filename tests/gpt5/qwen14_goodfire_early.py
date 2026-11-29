"""Fill B0–B17 of the Qwen3-14B native Goodfire-style atlas."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent/'tests/glm5/qwen14_mlp_atlas.py').is_file())
LEGACY = ROOT / 'tests/glm5'
sys.path[:0] = [str(ROOT), str(LEGACY)]

import goodfire_middle as native
from deploy.storage_policy import GIB, check_write, checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.natural_register_runner import snapshot
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan
from tools import provenance

C = native.C
SPEC = native.SPECS['qwen14']
BLOCKS = list(range(18))
SEED = 20261113
PEAK_GIB = 45
SOURCE = LEGACY / 'result/goodfire_middle_20261113_v2/qwen14'
RESULT = ROOT / 'tests/gpt5/result/qwen14_goodfire_early_v2'
ENTRY = ROOT / 'tests/gpt5/qwen14_goodfire_early.py'


def dependency_hashes():
    return {str(path.relative_to(ROOT)): file_sha(path) for path in
            [ENTRY, *[LEGACY / name for name in (
                'goodfire_middle.py', 'goodfire_middle_analysis.py', 'qwen14_mlp_atlas.py',
                'qwen14_mlp_analysis.py', 'qwen14_mlp_provenance.py', 'mlp_tail_finalize.py',
                'source_binding_resources.py')],
             ROOT / 'shared/dist_protocol/mechanism_trace.py']}


def prepare():
    dest = checked_dir(RESULT, 16 * 2**20, operation='冻结 Qwen3-14B 早段普查方案')
    plan_file = dest / 'plan.json'
    questions = dest / 'questions.jsonl'
    if plan_file.exists():
        raise FileExistsError('Frozen archive plan already present')
    old_plan = C.read(SOURCE / 'plan.json')
    token = np.load(SOURCE / 'tokens.npy', allow_pickle=False)
    docs = C.read(SOURCE / 'documents.json')['docs']
    if (old_plan['model_snapshot'] != SPEC['snapshot'] or len(docs) != 1024 or
            token.shape != (1024, C.LENGTH) or not np.array_equal(token, [row['tokens'] for row in docs])):
        raise ValueError('Historical corpus or model binding changed')
    if any(not doc.get('license') or not doc.get('revision') or doc.get('split') != split
           for split, (lo, hi) in C.SPLITS.items() for doc in docs[lo:hi]):
        raise ValueError('Corpus licenses or frozen family split are incomplete')
    if len({doc['doc_id'] for doc in docs}) != 1024:
        raise ValueError('Corpus document IDs are duplicated')
    with questions.open('wb') as f:
        for doc in docs:
            f.write(canonical({**doc, 'case_id': str(doc['doc_id'])}) + b'\n')
    sha = file_sha(questions)
    deps = dependency_hashes()
    split_sha = digest([[doc['doc_id'], doc['split']] for doc in docs])
    plan = {
        'schema': 'research_test_plan.v1', 'kind': 'real',
        'title': 'Qwen3-14B B0–B17 Goodfire 原生神经元早段普查',
        'objective': '补齐 Qwen3-14B 缺失的 313344 个原生 MLP 单元长语境档案，复用既有 B18–B39。',
        'principle': '同一 BF16 模型和自然文档，记录 G、V、SiLU(G)V、实际写入、正负极点与前缀预测。',
        'hypothesis': '在同一数值执行口径下，B18 的残差锚点可重现；早段部分单元的上下文预测优于完整词身份加语料来源对照。',
        'alternatives': '执行精度差异、当前 token 身份、文档来源、位置、词形与共现可造成重复响应。',
        'criteria': '自然语料普查以全部 18 块、1024 文档及八位置完整为准。各块 G/V 乘积逐值相等、MLP 输出相对 L2 ≤0.02、四篇 B18 残差锚点相对 L2 ≤0.02。两个留出分片中上下文 MSE ≤词哈希基线的 0.9 且优于其余对照才列预测候选。自然下一词只供评分，语义因果不升级。',
        'domains': ['KN', 'RS', 'GR'], 'family_ids': ['GOODFIRE-NATIVE-MLP', 'QWEN14-B0-B17'],
        'dataset': {'id': 'qwen14-goodfire-natural-1024', 'revision': 'middle-v2-reused',
                    'case_count': 1024, 'content_sha256': file_sha(SOURCE / 'tokens.npy'),
                    'split_manifest_sha256': split_sha, 'questions_file_sha256': sha,
                    'exposure': '同历史 B18–B28 的已用 1024 篇自然文档。两个分片用于本轮预测筛查，历史上已暴露。'},
        'acquisition': {'model_id': 'Qwen3-14B', 'model_snapshot': SPEC['snapshot'],
                        'tokenizer_sha256': file_sha(C.MODEL/'tokenizer.json'), 'inputs_sha256': sha,
                        'entrypoint_sha256': file_sha(ENTRY), 'questions_file_sha256': sha,
                        'code_sha256': digest(deps), 'environment_sha256': digest(runtime_identity()),
                        'precision': 'BF16', 'seed': SEED,
                        'generation': {'script_args': ['collect'], 'batch_size': 2, 'document_chunk': 256,
                                       'causal_attention': 'sdpa, CPU rotary inv_freq', 'next_token_position': 1006},
                        'capture': {'layers': BLOCKS, 'readouts': C.POSITIONS,
                                    'boundary': 'native gate, up, down input, normalized MLP input & output; all residual readouts; prefix extrema 512..1023'}},
        'analysis': {'method_version': 'goodfire-early-native-v2', 'code_sha256': digest(deps),
                     'scoring_sha256': file_sha(LEGACY/'goodfire_middle_analysis.py'),
                     'required_artifact_roles': ['native_field', 'evidence'],
                     'selection': {'source_files': deps, 'history_plan_sha256': file_sha(SOURCE/'plan.json'),
                                   'calibration': 'first 4 discovery documents, residual input to B18',
                                   'meaning': 'native census and descriptive held-out prediction only',
                                   'peak_gib': PEAK_GIB}},
        'entrypoint_sha256': file_sha(ENTRY), 'execution_args': ['collect'],
    }
    acq, analysis = validate_plan(plan)
    save(plan_file, plan)
    print(json.dumps({'plan': str(plan_file), 'plan_sha256': digest(plan),
                      'acquisition_key': acq, 'analysis_key': analysis}, ensure_ascii=False), flush=True)


def report_progress(stage, done=0, total=0, start=None, **fields):
    if stage in ('profiles', 'parameter_readout'):
        done, total = done + 28 * C.WIDTH, len(BLOCKS) * C.WIDTH
    if stage in ('predicted_layers', 'adjacent_boundaries'):
        done += 18
        total = len(BLOCKS) - (stage == 'adjacent_boundaries')
    elapsed = time.monotonic() - start if start else 0.0
    usage = native.resources()
    if (usage.get('shared_gpu_bytes') or 0) >= GIB:
        raise RuntimeError('GPU shared-memory budget reached')
    check_write(C.OUT)
    print(json.dumps({'stage': stage, 'done': done, 'total': total, 'elapsed_seconds': round(elapsed, 1),
                      'eta_seconds': round(elapsed * max(0, total-done) / done, 1) if done else None,
                      **usage, **fields}, ensure_ascii=False), flush=True)


def write_cases(out, docs):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.MODEL, local_files_only=True)
    field = np.load(out/'final-hidden.npy', mmap_mode='r')
    count = total = 0
    with C.GpuLease(), torch.inference_mode(), (out/'case_results.jsonl').open('wb') as stream:
        unembed = C.weight('lm_head.weight').cuda()
        for lo in range(0, len(docs), 16):
            h = torch.from_numpy(np.array(field[lo:lo+16, -1])).view(torch.bfloat16).cuda()
            observed = (h @ unembed.T).argmax(dim=-1).tolist()
            for doc, token in zip(docs[lo:lo+16], observed, strict=True):
                gold = doc['tokens'][C.POSITIONS[-1]+1]
                stream.write(canonical({'case_id': doc['case_id'], 'split': doc['split'],
                                        'position': C.POSITIONS[-1], 'answer_ids': [gold], 'output_id': token,
                                        'output': tok.decode([token]), 'correct': token == gold}) + b'\n')
                count += int(token == gold)
                total += 1
            stream.flush()
    return {'natural_token_top1_correct': count, 'documents': total}


def collect():
    import torch
    import qwen14_mlp_analysis as profile
    import goodfire_middle_analysis as analysis

    out = Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    questions = Path(os.environ['AI2050_TEST_QUESTIONS']).resolve(strict=True)
    record = C.read(questions.parent/'review.json')
    preflight = C.read(questions.parent/'preflight.json')
    plan = C.read(questions.parent/'protocol.json')
    if (not out.is_relative_to((ROOT/'tests/gpt5/result/routine-work').resolve()) or
            file_sha(questions) != plan['dataset']['questions_file_sha256'] or
            digest(plan) != preflight['plan_sha256'] or
            file_sha(SOURCE/'plan.json') != plan['analysis']['selection']['history_plan_sha256'] or
            dependency_hashes() != plan['analysis']['selection']['source_files']):
        raise ValueError('Working directory, registered material or frozen code identity invalid')
    C.OUT = C.STORE = native.OUT = out
    C.RUN = native.RUN = record['server_run_id']
    C.BLOCKS = native.BLOCKS = BLOCKS
    native.SPEC = SPEC
    native.MODEL_KEY = 'qwen14'
    C.context = native.context
    C.log = native.log = report_progress

    def write(path, body):
        if path.name == 'neighbor-summary.json':
            body = {**body, 'scope': 'All source units searched. Rollout starts at observed B0 A. Correlation is not a causal edge.'}
        save(path, {**body, 'kind': 'real', 'run_id': C.RUN,
                    'model_snapshot': SPEC['snapshot'], 'provenance': identity})

    C.save_json = native.write = write
    report_progress('verifying_snapshot')
    if not torch.cuda.is_available() or snapshot(C.MODEL) != SPEC['snapshot']:
        raise RuntimeError('Verified Qwen3-14B BF16 snapshot and CUDA required')
    os.environ['GIT_CONFIG_COUNT'] = '1'
    os.environ['GIT_CONFIG_KEY_0'] = 'safe.directory'
    os.environ['GIT_CONFIG_VALUE_0'] = str(ROOT)
    identity = provenance.provenance(C.MODEL, SEED, 'qwen14_goodfire_early')
    identity['model_revision'] = SPEC['snapshot']
    docs = [json.loads(line) for line in questions.read_bytes().splitlines()]
    tokens = np.array([doc['tokens'] for doc in docs], dtype=np.int32)
    np.save(out/'tokens.npy', tokens)
    write(out/'documents.json', {'docs': docs, 'positions': C.POSITIONS})
    rows = tokens.shape[0] * len(C.POSITIONS)
    raw_bytes = len(BLOCKS) * (rows * 2 * (3*C.WIDTH + 2*C.DIM) + 6*C.WIDTH*C.DIM)
    hidden_bytes = rows * 42 * 2 * C.DIM
    local_plan = {'blocks': BLOCKS, 'width': C.WIDTH, 'resources': {'raw_bytes': raw_bytes, 'all_hidden_bytes': hidden_bytes}}
    write(out/'plan.json', local_plan)
    write(out/'analysis-plan.json', {'frozen_plan_sha256': digest(plan), 'positions': C.POSITIONS, 'splits': C.SPLITS})
    # The shared collector uses this callback to check the already registered local plan.
    native.require_admission = lambda: local_plan
    # The exact shape and runtime were previously qualified on the same snapshot and corpus.
    write(out/'pilot.json', {'scope': 'Historical execution reused; independent four-document B18 boundary check required.'})
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    native.collect()
    behavior = write_cases(out, docs)
    previous = np.load(SOURCE/'hidden-all.npy', mmap_mode='r')[:4, 18]
    actual = np.load(out/'hidden-all.npy', mmap_mode='r')[:4, 18]
    reference, current = C.unbits(previous), C.unbits(actual)
    rel = float(np.linalg.norm(current-reference)/max(float(np.linalg.norm(reference)), 1e-12))
    write(out/'native-replay.json', {'block_input': 18, 'documents': 4, 'shape': actual.shape,
                                   'bitwise': bool(np.array_equal(previous, actual)), 'relative_L2': rel})
    artifacts = [{'path': path.name, 'role': 'native_field', 'retention': 'important'} for path in sorted(out.glob('*.npy'))
                 if '-W-' not in path.name]
    artifacts += [{'path': path, 'role': 'evidence', 'retention': 'important'} for path in
                  ('collection.json', 'prefix-extrema.npz', 'native-replay.json', 'analysis-plan.json')]
    write(out/'artifacts.json', {'schema': 'research_test_files.v1', 'files': artifacts})
    if not np.isfinite(rel) or rel > .02:
        raise RuntimeError('B18 reference boundary did not pass; keep captured fields for diagnosis')
    profile.profiles()
    analysis.predict()
    # The historical adjacent-layer routine uses B18 only as its rollout origin.
    previous_data = analysis.data
    analysis.data = lambda block, field: previous_data(BLOCKS[0] if block == 18 else block, field)
    analysis.neighbors()
    profile.readout()
    for pattern in ('*-profile.json', '*-cues.json', '*-readout.json', '*-prediction.json', '*-prediction.npz',
                    '*-predictor.npz', 'prediction-summary.json', 'neighbor-summary.json'):
        artifacts.extend({'path': p.name, 'role': 'evidence', 'retention': 'important'} for p in sorted(out.glob(pattern)))
    write(out/'artifacts.json', {'schema': 'research_test_files.v1', 'files': artifacts})
    write(out/'conclusion.json', {'technical_gate': True, 'blocks': BLOCKS, 'unit_count': len(BLOCKS)*C.WIDTH,
                                'positions': C.POSITIONS, 'B18_relative_L2': rel, **behavior,
                                'analysis_scope': 'native data, lexical candidates, response prediction and parameter readout; semantic and causal confirmation not tested'})
    report_progress('complete', len(BLOCKS)*C.WIDTH, len(BLOCKS)*C.WIDTH)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'collect'])
    {'prepare': prepare, 'collect': collect}[parser.parse_args().stage]()
