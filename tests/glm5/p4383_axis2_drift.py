"""P4383: prediction-1 — qwen axis-2 collapse-class drift across steps
(zero GPU, from P4380 frozen hists; axes 0/1 and gemma as controls).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

RES = os.path.join(HERE, 'result', 'p4383_axis2_drift')
P80 = os.path.join(HERE, 'result', 'p4380_pure_endpoint')

G_CHANGES = 2
G_SHARE = 0.7


def log(msg):
    print(msg, flush=True)


def sha256_file(fp):
    with open(fp, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def selftest():
    h = np.array([[2, 6, 2], [3, 3, 4], [1, 1, 8], [5, 5, 0]])
    maj = [int(a.argmax()) for a in h]
    sh = [float(a.max() / a.sum()) for a in h]
    assert maj == [1, 2, 2, 0]
    changes = sum(1 for i in range(1, 4) if maj[i] != maj[i - 1])
    assert changes == 2
    assert abs(sh[0] - 0.6) < 1e-12
    # row sums consistency
    assert (h.sum(1) == [10, 10, 10, 10]).all()
    log('SELFTEST PASS')


def run_model(model):
    os.makedirs(RES, exist_ok=True)
    prereg_sha = sha256_file(os.path.join(HERE, 'p4383_PREREG_v1.md'))
    z = np.load(os.path.join(P80, f'raw_{model}.npz'))
    # valid mask per step (recompute from P4342 base + P4340 ks)
    raw40 = np.load(os.path.join(HERE, 'result', 'p4340_src_dm',
                                 f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    valid_masks = {}
    for si in range(1, 5):
        base = np.load(os.path.join(HERE, 'result', 'p4342_margin_decomp',
                                    f'base_{model}_step{si}.npz'))['base']
        valid_masks[si] = np.argmax(base.astype(np.float64), axis=1) == ks
    table = {}
    for j in range(3):
        for s in ('+', '-'):
            for g in ('g8', 'g4'):
                hists = []
                for si in range(1, 5):
                    hk = f'{si}:ax{j}{s}_{g}_hist'
                    if hk in z.files:
                        hists.append(z[hk])
                    else:
                        am = z[f'{si}:ax{j}{s}_{g}_am'].astype(np.int64)
                        hists.append(np.bincount(am[valid_masks[si]],
                                                 minlength=3))
                maj = [int(h.argmax()) for h in hists]
                share = [round(float(h.max() / h.sum()), 4) for h in hists]
                changes = sum(1 for i in range(1, 4)
                              if maj[i] != maj[i - 1])
                table[f'ax{j}{s}_{g}'] = dict(
                    majority=maj, share=share, changes=changes,
                    mean_share=round(float(np.mean(share)), 4))
    # verdict for the registered target: qwen ax2 g8
    key = 'ax2+_g8'
    t = table[key]
    if model == 'qwen':
        if t['changes'] >= G_CHANGES and t['mean_share'] < G_SHARE:
            verdict = 'DRIFT_CONFIRMED'
        elif t['changes'] == 0 and t['mean_share'] < G_SHARE:
            verdict = 'STABLE_MIXED'
        else:
            verdict = 'DRIFT_AMBIGUOUS'
    else:
        # gemma registered target: ax0+ (impure 0.699)
        t = table['ax0+_g8']
        if t['changes'] >= G_CHANGES and t['mean_share'] < G_SHARE:
            verdict = 'DRIFT_CONFIRMED'
        elif t['changes'] == 0 and t['mean_share'] < G_SHARE:
            verdict = 'STABLE_MIXED'
        else:
            verdict = 'DRIFT_AMBIGUOUS'
    report = dict(prereg_sha=prereg_sha, model=model, verdict=verdict,
                  target=key if model == 'qwen' else 'ax0+_g8',
                  gate=dict(changes_threshold=G_CHANGES,
                            share_threshold=G_SHARE),
                  arms=table,
                  steps_table=[dict(arm=k, majority=v['majority'],
                                    share=v['share'],
                                    changes=v['changes'])
                               for k, v in table.items()])
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    tgt = table[key if model == 'qwen' else 'ax0+_g8']
    log(f'VERDICT {model} = {verdict} maj={tgt["majority"]} '
        f'share={tgt["share"]}')
    for k, v in table.items():
        log(f'  {k}: maj={v["majority"]} share={v["share"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--model', default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'main':
        run_model(a.model)


if __name__ == '__main__':
    main()
