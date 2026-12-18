# P4371 — 剂量匹配的协同/正交分解（PREREG v1, 2026-12-16 22:32 冻结）
# GPU 小：lambda 剂量单轴/全空间臂 + P4369/P4340 位级锚。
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

RES = os.path.join(HERE, 'result', 'p4371_dose_synth_decomp')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P69_RES = os.path.join(HERE, 'result', 'p4369_interf_paircomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4371_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

AXES = [0, 1, 2]
CS = [1, 4]
G_ANCH = 0.02
G_SYN = 0.10
G_ORTH = 0.10
G_ORTH_N = 0.05
P40_C1_REF = {'qwen': 0.2176, 'gemma': 0.2297}
CLS_WORDS = ['水果', '动物', '家电']
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def spec_counts(am, kd, ks, valid):
    """(own_kd, own_ks, third) fractions within valid."""
    n = int(valid.sum())
    kd_f = float((am == kd)[valid].sum()) / n
    ks_f = float((am == ks)[valid].sum()) / n
    return kd_f, ks_f, 1.0 - kd_f - ks_f


def selftest():
    assert AXES == [0, 1, 2] and CS == [1, 4]
    assert G_ANCH == 0.02 and G_SYN == 0.10
    assert G_ORTH == 0.10 and G_ORTH_N == 0.05
    # trap-1: spec algebra
    kd = np.array([0, 1, 2, 0])
    ks = np.array([1, 2, 0, 1])
    am = np.array([1, 2, 1, 0])
    valid = np.array([True, True, True, False])
    kdf, ksf, th = spec_counts(am, kd, ks, valid)
    assert abs(kdf - 0.0) < 1e-12 and abs(ksf - 2 / 3) < 1e-12
    assert abs(th - 1 / 3) < 1e-12
    # trap-2: orth decomposition identity (U orthonormal)
    rng = np.random.default_rng(11)
    U = np.linalg.qr(rng.standard_normal((8, 3)))[0].T
    D = rng.standard_normal((6, 8))
    proj = D @ U.T
    rec = proj @ U
    orth = D - rec
    assert np.abs((rec + orth) - D).max() < 1e-12
    n2 = (np.linalg.norm(D, axis=1) ** 2
          - np.linalg.norm(rec, axis=1) ** 2
          - np.linalg.norm(orth, axis=1) ** 2)
    assert np.abs(n2).max() < 1e-8
    # trap-3: lambda dose identity — per-row norm of (lam*proj)@U == d0
    d0 = np.linalg.norm(D @ U.T, axis=1)
    ds = np.linalg.norm(D @ U.T, axis=1)
    lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
    shift = (lam[:, None] * proj) @ U
    assert np.abs(np.linalg.norm(shift, axis=1) - d0).max() < 1e-10
    # trap-4: P4340 raw own-rate recompute matches frozen gate constants
    for mdl, ref in P40_C1_REF.items():
        z = np.load(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        vals = [np.nanmean(z[f'{si}:src_dm_c1']) for si in range(1, 5)]
        assert abs(float(np.mean(vals)) - ref) < 5e-4, (mdl, vals)
    log('selftest PASS')


def main(model):
    np.random.seed(4371)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)

    lam_all, proj_all, v_all = {}, {}, {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        proj = D @ U_src.T
        z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
        ds = np.linalg.norm(proj, axis=1)
        lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        lam_all[si] = lam
        proj_all[si] = proj
        v_all[si] = lam[:, None] * proj

    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store, steps_tab = {}, {}
    anch69_dev, anch40_dev = 0.0, 0.0
    p69_raw = np.load(os.path.join(P69_RES, f'raw_{model}.npz'))
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        D = z['Hd'].astype(np.float64) - Hr
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        lam = lam_all[si]
        proj = proj_all[si]
        v = v_all[si]
        row = {'n_valid': int(valid.sum())}

        def run(arm, Hp):
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            am = np.argmax(lg, axis=1)
            raw_store[f'{si}:{arm}_am'] = am.astype(np.int8)
            raw_store[f'{si}:{arm}_logits'] = lg.astype(np.float32)
            kdf, ksf, th = spec_counts(am, kd, ks, valid)
            row[arm] = dict(own_kd=round(kdf, 4), own_ks=round(ksf, 4),
                            third=round(th, 4))
            return am

        # P4369 anchor arms
        for j in AXES:
            for c in CS:
                coef = (c * lam) * v[:, j]
                am = run(f'ax{j}_c{c}', Hr + coef[:, None] * U_src[[j]])
                a69 = p69_raw[f'{si}:ax{j}_c{c}_am'].astype(np.int64)
                anch69_dev = max(anch69_dev, float(
                    (am[valid] != a69[valid]).mean()))
        for c in CS:
            coef = (c * lam)[:, None] * v
            am = run(f'full_c{c}', Hr + coef @ U_src)
            a69 = p69_raw[f'{si}:full_c{c}_am'].astype(np.int64)
            anch69_dev = max(anch69_dev, float(
                (am[valid] != a69[valid]).mean()))
        # P4340 anchor arm + synergy/orth arms
        for c in CS:
            run(f'srcdm_c{c}', Hr + ((c * lam)[:, None] * proj) @ U_src)
        for j in AXES:
            run(f'sgl{j}_c1',
                Hr + (lam * proj[:, j])[:, None] * U_src[[j]])
            run(f'neg{j}_c1',
                Hr - (lam * proj[:, j])[:, None] * U_src[[j]])
        for c in CS:
            run(f'fullD_c{c}', Hr + (c * lam)[:, None] * D)
        steps_tab[si] = row
        log(f'step {si}: ' + json.dumps(row))
    m.close()
    if anch69_dev > G_ANCH:
        raise RuntimeError(f'P4369 anchor FAIL dev={anch69_dev}')

    # ---- P4340 anchor (pooled own rate) ----
    def pooled_own(arm):
        num, den = 0.0, 0
        for si in range(1, 5):
            am = raw_store[f'{si}:{arm}_am'].astype(np.int64)
            base = np.load(os.path.join(
                P42_RES, f'base_{model}_step{si}.npz'))['base']
            valid = np.argmax(base.astype(np.float64), axis=1) == ks
            num += float((am == kd)[valid].sum())
            den += int(valid.sum())
        return num / den

    anch40_dev = abs(pooled_own('srcdm_c1') - P40_C1_REF[model])
    if anch40_dev > G_ANCH:
        raise RuntimeError(f'P4340 anchor FAIL dev={anch40_dev}')

    # ---- gates ----
    syn_gap = pooled_own('srcdm_c1') - max(
        pooled_own(f'sgl{j}_c1') for j in AXES)
    orth_diff = pooled_own('srcdm_c1') - pooled_own('fullD_c1')
    sign_tab = {}
    for j in AXES:
        sign_tab[f'ax{j}'] = dict(
            sgl_own_kd=round(pooled_own(f'sgl{j}_c1'), 4),
            neg_own_kd=round(pooled_own(f'neg{j}_c1'), 4),
            sgl_own_ks=round(1.0 - pooled_own(f'sgl{j}_c1')
                             - float(np.mean(
                                 [steps_tab[si][f'sgl{j}_c1']['third']
                                  for si in range(1, 5)])), 4))
    if orth_diff >= G_ORTH:
        orth_v = 'ORTH_INTERFERE'
    elif orth_diff <= -G_ORTH:
        orth_v = 'ORTH_GAIN'
    elif abs(orth_diff) < G_ORTH_N:
        orth_v = 'ORTH_NEUTRAL'
    else:
        orth_v = 'ORTH_MARGIN'
    syn_v = 'SYN' if syn_gap >= G_SYN else 'NO_SYN'
    verdict = f'{orth_v}+{syn_v}'
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        gate=dict(
            anch69_dev=round(anch69_dev, 6),
            anch40_dev=round(anch40_dev, 6),
            syn_gap=round(float(syn_gap), 4),
            orth_diff=round(float(orth_diff), 4),
            srcdm_c1_own=round(pooled_own('srcdm_c1'), 4),
            fullD_c1_own=round(pooled_own('fullD_c1'), 4),
            best_sgl_c1_own=round(float(max(
                pooled_own(f'sgl{j}_c1') for j in AXES)), 4),
            sign_tab=sign_tab),
        steps=steps_tab)
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        ks=ks, kd=kd, **raw_store)
    log(f'VERDICT {model} = {verdict} syn_gap={syn_gap:.4f} '
        f'orth_diff={orth_diff:.4f} anch69={anch69_dev:.4f} '
        f'anch40={anch40_dev:.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'])
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    else:
        main(args.model)
