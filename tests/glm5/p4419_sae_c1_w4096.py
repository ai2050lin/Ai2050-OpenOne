# -*- coding: utf-8 -*-
"""P4419 thin driver: width 16384 -> 4096, everything else = P4409 C1.

Single-variable rerun over the frozen P4409 pipeline (precedent: P4416).
Post-training: computes encoder-row / decoder-col cosine metrics from
sae_final.pt (saved BEFORE verdict by the pipeline) and stores them
alongside report.json as metrics_collapse.json.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import p4409_sae_c_train as T

T.WIDTH = 4096
T.SEGS['c1'] = dict(model='qwen3-4b', layers=36, hidden=2560, layer_idx=34,
                    steps=16000, res='p4419_sae_c1_w4096', g_recon=0.85)
T.PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4419_PREREG_v1.md'), 'rb').read()).hexdigest()


def row_cos_stats(W, seed, n_pairs=300000):
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, W.shape[0], n_pairs)
    j = rng.integers(0, W.shape[0], n_pairs)
    ok = i != j
    cos = (Wn[i[ok]] * Wn[j[ok]]).sum(1)
    return dict(mean=round(float(cos.mean()), 4),
                q95=round(float(np.quantile(cos, 0.95)), 4),
                q99=round(float(np.quantile(cos, 0.99)), 4),
                max=round(float(cos.max()), 4),
                frac_gt02=round(float((cos > 0.2).mean()), 6))


def col_cos_stats(W, seed, n_pairs=300000):
    Wn = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, W.shape[1], n_pairs)
    j = rng.integers(0, W.shape[1], n_pairs)
    ok = i != j
    cos = (Wn[:, i[ok]] * Wn[:, j[ok]]).sum(0)
    return dict(mean=round(float(cos.mean()), 4),
                q99=round(float(np.quantile(cos, 0.99)), 4),
                max=round(float(cos.max()), 4))


def selftest():
    import torch
    T.selftest()
    assert T.WIDTH == 4096 and T.SEGS['c1']['steps'] == 16000
    assert T.SEGS['c1']['res'] == 'p4419_sae_c1_w4096'
    assert len(T.PREREG_SHA) == 64
    # cos metric sanity on synthetic correlated rows
    W = torch.randn(100, 16)
    W[10] = W[0] * 2
    s = row_cos_stats(W.numpy(), seed=1, n_pairs=20000)
    assert s['max'] > 0.99
    log = T.log
    log('P4419 selftest PASS (overrides + metrics)')


def smoke():
    T.smoke('c1')


def post_metrics():
    """collapse metrics from the saved dictionary (pipeline already
    saved sae_final.pt before writing report.json)."""
    import torch
    res_dir = os.path.join(HERE, 'result', 'p4419_sae_c1_w4096')
    sd = torch.load(os.path.join(res_dir, 'sae_final.pt'),
                    map_location='cpu')
    m = dict(enc_cos=row_cos_stats(sd['enc']['weight'].numpy(), seed=4419),
             dec_cos=col_cos_stats(sd['dec']['weight'].numpy(), seed=4419),
             anchors_ref='result/p4418_baseline_anchors.json (sha 4f643540)')
    with open(os.path.join(res_dir, 'metrics_collapse.json'), 'w',
              encoding='utf-8') as f:
        json.dump(m, f, indent=1)
    T.log(f'collapse metrics: {json.dumps(m)}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        T.train_seg('c1')
        post_metrics()
