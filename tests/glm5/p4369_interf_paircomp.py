# P4369 — 轴间干涉的类对竞争检验（PREREG v1, 2026-12-16 22:18 冻结）
# GPU 小：P4346 单轴臂+full3 臂重跑，逐句 argmax 谱分辨类对锁定 vs 竞争漂移。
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

RES = os.path.join(HERE, 'result', 'p4369_interf_paircomp')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P46_RES = os.path.join(HERE, 'result', 'p4346_axis_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4369_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

AXES = [0, 1, 2]
LAMBDAS = [1, 4]
G_3RD_LOCK = 0.15
G_3RD_SATUR = 0.30
G_FULL_DRIFT = 0.10
G_FULL_SUPPRESS = 0.80
P46_TOL = 0.02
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
    third = 1.0 - kd_f - ks_f
    return kd_f, ks_f, third


def selftest():
    assert AXES == [0, 1, 2] and LAMBDAS == [1, 4]
    assert G_3RD_LOCK == 0.15 and G_3RD_SATUR == 0.30
    assert G_FULL_DRIFT == 0.10 and G_FULL_SUPPRESS == 0.80
    assert P46_TOL == 0.02
    # trap-1: spec algebra
    kd = np.array([0, 1, 2, 0])
    ks = np.array([1, 2, 0, 1])
    am = np.array([1, 2, 1, 0])
    valid = np.ones(4, bool)
    kd_f, ks_f, third = spec_counts(am, kd, ks, valid)
    assert abs(kd_f - 0.25) < 1e-9 and abs(ks_f - 0.5) < 1e-9
    assert abs(third - 0.25) < 1e-9
    # trap-2: third with am==kd everywhere
    kd_f, ks_f, third = spec_counts(np.array([0, 1, 2, 0]), kd, ks, valid)
    assert kd_f == 1.0 and third == 0.0
    # trap-3: materials + P4346 raw presence
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        assert os.path.exists(os.path.join(P46_RES, f'raw_{mdl}.npz'))
        raw46 = np.load(os.path.join(P46_RES, f'raw_{mdl}.npz'))
        for si in range(1, 5):
            for j in AXES:
                for c in LAMBDAS:
                    assert f'{si}:ax{j}_c{c}' in raw46.files
        # dose anchor
        U_src, _ = P19.source_subspaces(mdl, P19.LAYERS_BY_MODEL[mdl] - 1)
        z0 = np.load(os.path.join(P38_RES, f'states_{mdl}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
        ref = 733.93 if mdl == 'qwen' else 12283.86
        assert abs(d0_med - ref) / ref < 0.01
    log('selftest PASS')


def main(model):
    np.random.seed(4369)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)

    # P4346-isomorphic covariates: lam, v_all (per-step)
    lam_all, v_all = {}, {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        proj = D @ U_src.T
        ds = np.linalg.norm(proj, axis=1)
        z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
        lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        lam_all[si] = lam
        v_all[si] = lam[:, None] * proj

    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store, steps_tab = {}, {}
    p46_raw = np.load(os.path.join(P46_RES, f'raw_{model}.npz'))
    p46_max_dev = 0.0
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        row = {}
        for j in AXES:
            for c in LAMBDAS:
                coef = (c * lam_all[si] * v_all[si][:, j])
                Hp = Hr + coef[:, None] * U_src[[j]]
                lg = P19.cls_logits_batch(m, Hp.astype(np.float32),
                                          tok_ids)
                am = np.argmax(lg, axis=1)
                raw_store[f'{si}:ax{j}_c{c}_logits'] = \
                    lg.astype(np.float32)
                raw_store[f'{si}:ax{j}_c{c}_am'] = am.astype(np.int8)
                kd_f, ks_f, third = spec_counts(am, kd, ks, valid)
                row[f'ax{j}_c{c}'] = dict(
                    own_kd=round(kd_f, 4), own_ks=round(ks_f, 4),
                    third=round(third, 4))
                # P4346 cross-phase anchor (own vector)
                f46 = p46_raw[f'{si}:ax{j}_c{c}']
                agree = float(((am == kd).astype(np.float32)
                               == f46)[valid].mean())
                p46_max_dev = max(p46_max_dev, 1.0 - agree)
        # full-3-axis arms (all axes amplified simultaneously)
        for c in LAMBDAS:
            coef = (c * lam_all[si])[:, None] * v_all[si]
            Hp = Hr + coef @ U_src
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            am = np.argmax(lg, axis=1)
            raw_store[f'{si}:full_c{c}_logits'] = lg.astype(np.float32)
            raw_store[f'{si}:full_c{c}_am'] = am.astype(np.int8)
            kd_f, ks_f, third = spec_counts(am, kd, ks, valid)
            row[f'full_c{c}'] = dict(own_kd=round(kd_f, 4),
                                     own_ks=round(ks_f, 4),
                                     third=round(third, 4))
        steps_tab[si] = row
        log(f'step {si}: ' + json.dumps(row))
    m.close()
    if p46_max_dev > P46_TOL:
        raise RuntimeError(f'P4346 anchor FAIL disagree={p46_max_dev}')

    # ---- gates (pooled over steps, c1 arms) ----
    # need per-step valid masks again
    valids = {}
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valids[si] = np.argmax(base.astype(np.float64), axis=1) == ks

    def get_am(si, arm):
        return raw_store[f'{si}:{arm}_am'].astype(np.int64)

    # pooled third over single-axis c1 arms
    thirds_single, n_tot = [], 0
    for si in range(1, 5):
        for j in AXES:
            am = get_am(si, f'ax{j}_c1')
            _, _, third = spec_counts(am, kd, ks, valids[si])
            thirds_single.append(third * valids[si].sum())
            n_tot += int(valids[si].sum())
    third_single = float(np.sum(thirds_single) / n_tot)

    # full vs best single: best axis by own_kd pooled (c1)
    own_by_axis = {}
    for j in AXES:
        vals = []
        for si in range(1, 5):
            am = get_am(si, f'ax{j}_c1')
            kd_f, _, _ = spec_counts(am, kd, ks, valids[si])
            vals.append(kd_f * valids[si].sum())
        own_by_axis[j] = float(np.sum(vals) / n_tot)
    best_j = max(own_by_axis, key=own_by_axis.get)

    third_full, agree_list = [], []
    for si in range(1, 5):
        am_f = get_am(si, 'full_c1')
        kd_f, _, third = spec_counts(am_f, kd, ks, valids[si])
        third_full.append(third * valids[si].sum())
        am_b = get_am(si, f'ax{best_j}_c1')
        agree_list.append(float((am_f == am_b)[valids[si]].mean()))
    third_full = float(np.sum(third_full) / n_tot)
    agree_fs = float(np.mean(agree_list))

    if third_single < G_3RD_LOCK:
        lock_v = 'PAIR_LOCKED'
    elif third_single >= G_3RD_SATUR:
        lock_v = 'SATURATION'
    else:
        lock_v = 'PARTIAL_LOCKED'
    if third_full - third_single >= G_FULL_DRIFT:
        full_v = 'COMPETITION_DRIFT'
    elif agree_fs >= G_FULL_SUPPRESS:
        full_v = 'DOMINANT_SUPPRESS'
    else:
        full_v = 'MIXED'
    verdict = f'INTERF_{lock_v}_{full_v}'

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(
                   G_3RD_LOCK=G_3RD_LOCK, G_3RD_SATUR=G_3RD_SATUR,
                   G_FULL_DRIFT=G_FULL_DRIFT,
                   G_FULL_SUPPRESS=G_FULL_SUPPRESS,
                   p46_max_disagree=round(p46_max_dev, 4),
                   third_single_c1=round(third_single, 4),
                   third_full_c1=round(third_full, 4),
                   own_by_axis_c1={str(k): round(v, 4)
                                   for k, v in own_by_axis.items()},
                   best_axis=int(best_j),
                   agree_full_bestsingle=round(agree_fs, 4),
                   steps={str(k): v for k, v in steps_tab.items()}))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd, **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} third_single={third_single:.4f} '
        f'third_full={third_full:.4f} agree_fs={agree_fs:.4f} '
        f'best_axis={best_j}')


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
