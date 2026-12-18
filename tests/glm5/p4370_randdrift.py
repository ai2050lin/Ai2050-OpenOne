# P4370 — rand 大剂量塌缩类决定机制（PREREG v1, 2026-12-16 22:23 冻结）
# GPU 小：8 rand 方向×4 步×c8，检验塌缩类=逐句 delta 对齐符号预测。
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4370_randdrift')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4370_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

N_RAND = 8
C_DOSE = 8.0
D0MED_REF = {'qwen': 733.93, 'gemma': 12283.86}
G_PROJ = 0.60
G_STATE = 0.40
BASELINE_MARGIN = 0.10
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    assert N_RAND == 8 and C_DOSE == 8.0
    assert G_PROJ == 0.60 and G_STATE == 0.40
    assert BASELINE_MARGIN == 0.10
    # trap-1: P1 predictor algebra
    rng = np.random.default_rng(3)
    D = rng.standard_normal((50, 16))
    u = rng.standard_normal(16)
    u /= np.linalg.norm(u)
    proj = D @ u
    kd = rng.integers(0, 3, 50)
    ks = (kd + rng.integers(1, 3, 50)) % 3
    pred = np.where(proj > 0, kd, ks)
    assert set(np.unique(pred)) <= {0, 1, 2}
    # perfect-alignment synthetic: argmax follows proj sign
    am = np.where(proj > 0, kd, ks)
    acc = float((am == pred).mean())
    assert acc == 1.0
    # trap-2: materials + dose anchor
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        U_src, _ = P19.source_subspaces(mdl, P19.LAYERS_BY_MODEL[mdl] - 1)
        z0 = np.load(os.path.join(P38_RES, f'states_{mdl}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
        ref = D0MED_REF[mdl]
        assert abs(d0_med - ref) / ref < 0.01, (mdl, d0_med)
    log('selftest PASS')


def main(model):
    np.random.seed(4370)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store, steps_tab = {}, {}
    acc_num, acc_den = 0.0, 0
    kd_num, ks_num = 0.0, 0.0
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        D = (np.load(os.path.join(
            P38_RES, f'states_{model}_step{si}.npz'))
            ['Hd'].astype(np.float64) - Hr)
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        row = {}
        for k in range(N_RAND):
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(
                rng.standard_normal((3, Hr.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            Hp = Hr + (C_DOSE * D0MED_REF[model]) * u
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            am = np.argmax(lg, axis=1)
            raw_store[f'{si}:r{k}_am'] = am.astype(np.int8)
            raw_store[f'{si}:r{k}_logits'] = lg.astype(np.float32)
            # P1 predictor
            proj = D @ u
            pred = np.where(proj > 0, kd, ks)
            acc = float((am == pred)[valid].sum())
            acc_num += acc
            acc_den += int(valid.sum())
            kd_num += float((am == kd)[valid].sum())
            ks_num += float((am == ks)[valid].sum())
            hist = np.bincount(am[valid], minlength=3)
            row[f'r{k}'] = dict(
                hist=[int(x) for x in hist],
                maxfrac=round(float(hist.max() / valid.sum()), 4),
                acc=round(acc / valid.sum(), 4))
        steps_tab[si] = row
        log(f'step {si}: ' + ' '.join(
            f"r{k}:mf={row[f'r{k}']['maxfrac']},acc={row[f'r{k}']['acc']}"
            for k in range(N_RAND)))
    m.close()
    p1_acc = acc_num / acc_den
    kd_freq = kd_num / acc_den
    ks_freq = ks_num / acc_den
    baseline = max(kd_freq, ks_freq)
    if p1_acc >= G_PROJ and p1_acc >= baseline + BASELINE_MARGIN:
        verdict = 'RANDDRIFT_PROJ'
    elif p1_acc < G_STATE or p1_acc < baseline + BASELINE_MARGIN:
        verdict = 'RANDDRIFT_STATE'
    else:
        verdict = 'RANDDRIFT_PARTIAL'

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(N_RAND=N_RAND, C_DOSE=C_DOSE,
                         G_PROJ=G_PROJ, G_STATE=G_STATE,
                         BASELINE_MARGIN=BASELINE_MARGIN,
                         p1_acc=round(p1_acc, 4),
                         kd_freq=round(kd_freq, 4),
                         ks_freq=round(ks_freq, 4),
                         baseline=round(baseline, 4),
                         steps={str(k): v for k, v in steps_tab.items()}))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd,
                        **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} p1_acc={p1_acc:.4f} '
        f'baseline={baseline:.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
