# P4363 — 摧毁 regime 类分布直接验证（PREREG v1, 2026-12-16 21:58 冻结）
# 分辨均匀随机摧毁 vs 退化吸引子摧毁：逐句 3 类 argmax 直方图 + 跨臂一致性。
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
from scipy.stats import chi2 as chi2dist  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4363_destr_classdist')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P47_RES = os.path.join(HERE, 'result', 'p4347_synth_axis')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4363_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

GAMMAS = [2.0, 4.0, 8.0]
MAIN_AXIS = {'qwen': 0, 'gemma': 1}
D0MED_REF = {'qwen': 733.93, 'gemma': 12283.86}
DESTR_G = [4.0, 8.0]          # destruction regime gammas (frozen)
CONS_ARMS = ('+', '-', 'rand')  # g8 triple for attractor gate
EFFECT_MIN = 0.05             # max_class_frac - 1/3 threshold
CONS_SAME = 0.20              # obs >= E + 0.20 -> SINGLE_ATTRACTOR
CONS_INDEP = 0.05             # |obs - E| < 0.05 -> INDEPENDENT_RANDOM
A0_TOL = 1e-4
P47_TOL = 0.02
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def hist_chi2(counts):
    """3-class uniformity chi2. counts: array of 3 ints."""
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.sum()
    exp = n / 3.0
    stat = float(((counts - exp) ** 2 / exp).sum())
    return stat, float(chi2dist.sf(stat, 2))


def triple_agree(a, b, c, valid):
    """Fraction of valid sentences where three argmax vectors agree."""
    same = (a == b) & (b == c)
    return float(same[valid].mean())


def indep_expect(a, b, c, valid):
    """E[triple agreement] under independence = sum_c p_c^3 (pooled)."""
    pool = np.concatenate([a[valid], b[valid], c[valid]])
    p = np.bincount(pool, minlength=3) / len(pool)
    return float((p ** 3).sum())


def selftest():
    assert GAMMAS == [2.0, 4.0, 8.0]
    assert MAIN_AXIS == {'qwen': 0, 'gemma': 1}
    assert DESTR_G == [4.0, 8.0] and CONS_ARMS == ('+', '-', 'rand')
    assert EFFECT_MIN == 0.05 and CONS_SAME == 0.20 and CONS_INDEP == 0.05
    # trap-1: chi2 uniformity direction
    stat, p_unif = hist_chi2([52, 52, 52])
    assert p_unif == 1.0, p_unif
    stat, p_peak = hist_chi2([150, 3, 3])
    assert p_peak < 1e-6, p_peak
    stat, p_mid = hist_chi2([70, 50, 36])
    assert p_mid < 0.05, p_mid
    # trap-2: triple agreement on independent random ~ E; identical = 1
    rng = np.random.default_rng(11)
    n = 100000
    a = rng.integers(0, 3, n)
    b = rng.integers(0, 3, n)
    c = rng.integers(0, 3, n)
    valid = np.ones(n, bool)
    obs = triple_agree(a, b, c, valid)
    e = indep_expect(a, b, c, valid)
    assert abs(obs - e) < 0.01, (obs, e)
    assert abs(e - 1.0 / 9.0) < 0.01, e
    assert triple_agree(a, a, a, valid) == 1.0
    # trap-3: materials exist for both models
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        assert os.path.exists(os.path.join(P47_RES, f'raw_{mdl}.npz'))
        assert os.path.exists(os.path.join(P47_RES, f'report_{mdl}.json'))
        # trap-4: dose anchor (frozen d0_med recompute, zero GPU)
        z0 = np.load(os.path.join(P38_RES, f'states_{mdl}_step0.npz'))
        U_src, _ = P19.source_subspaces(mdl,
                                        P19.LAYERS_BY_MODEL[mdl] - 1)
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
        ref = D0MED_REF[mdl]
        assert abs(d0_med - ref) / ref < 0.01, (mdl, d0_med, ref)
        # trap-5: main axis matches P4346 frozen rule
        rep46 = json.load(open(os.path.join(
            HERE, 'result', 'p4346_axis_decomp', f'report_{mdl}.json')))
        af = rep46['gate']['axis_flip_c1']
        assert int(max(af, key=lambda j: af[j])) == MAIN_AXIS[mdl]
    log('selftest PASS')


def main(model):
    np.random.seed(4363)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    jstar = MAIN_AXIS[model]
    w = U_src[jstar]
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    rows = []
    ents = P19.new_entities()
    for ksw in P19.CLS_WORDS:
        for kdw in P19.CLS_WORDS:
            if kdw == ksw:
                continue
            for _d, _c, e in ents:
                rows.append((ksw, kdw, e))
    assert len(rows) == 156

    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w2] for w2 in P19.CLS_WORDS]
    # dose anchor recompute (identical to P4347 main, asserted in selftest)
    z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
    D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
    d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
    assert abs(d0_med - D0MED_REF[model]) / D0MED_REF[model] < 0.01
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store = {}
    steps_tab = {}
    a0_max_dev = 0.0
    p47_raw = np.load(os.path.join(P47_RES, f'raw_{model}.npz'))
    p47_max_dev = 0.0
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        # A0 anchor: recomputed base logits vs frozen P4342 base
        lg0 = P19.cls_logits_batch(m, Hr.astype(np.float32), tok_ids)
        dev0 = float(np.abs(lg0 - base).max())
        a0_max_dev = max(a0_max_dev, dev0)
        if dev0 > A0_TOL:
            m.close()
            raise RuntimeError(f'A0 anchor FAIL step{si} dev={dev0}')
        raw_store[f'{si}:A0'] = lg0.astype(np.float32)
        row = {'A0_own': round(float((np.argmax(lg0, 1) == kd)[valid]
                                    .mean()), 4),
               'A0_dev': round(dev0, 6)}
        # intervention arms, construction identical to P4347
        arms = {}
        for sname, sign in (('+', 1.0), ('-', -1.0)):
            for g in GAMMAS:
                Hp = Hr + sign * g * d0_med * w
                lg = P19.cls_logits_batch(m, Hp.astype(np.float32),
                                          tok_ids)
                key = f'ax{jstar}{sname}_g{g}'
                arms[key] = lg
                am = np.argmax(lg, axis=1)
                raw_store[f'{si}:{key}_logits'] = lg.astype(np.float32)
                raw_store[f'{si}:{key}_am'] = am.astype(np.int8)
                own = float((am == kd)[valid].mean())
                row[f'{key}_own'] = round(own, 4)
                hist = np.bincount(am[valid], minlength=3)
                row[f'{key}_hist'] = [int(x) for x in hist]
                # cross-phase anchor vs P4347 stored own vector
                f47 = p47_raw[f'{si}:{sname}_g{g}']
                agree = float(((am == kd).astype(np.float32)
                               == f47)[valid].mean())
                p47_max_dev = max(p47_max_dev, 1.0 - agree)
        rng = np.random.default_rng(4347 + si)
        Q = P19.orthonormal_rows(rng.standard_normal((3, Hr.shape[1])))
        u = Q[0] / np.linalg.norm(Q[0])
        Hp = Hr + (8.0 * D0MED_REF[model]) * u
        lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
        arms['rand_c8'] = lg
        am = np.argmax(lg, axis=1)
        raw_store[f'{si}:rand_c8_logits'] = lg.astype(np.float32)
        raw_store[f'{si}:rand_c8_am'] = am.astype(np.int8)
        own = float((am == kd)[valid].mean())
        row['rand_c8_own'] = round(own, 4)
        row['rand_c8_hist'] = [int(x) for x in
                               np.bincount(am[valid], minlength=3)]
        f47 = p47_raw[f'{si}:rand_c8']
        agree = float(((am == kd).astype(np.float32) == f47)[valid].mean())
        p47_max_dev = max(p47_max_dev, 1.0 - agree)
        steps_tab[si] = row
        log(f'step {si}: ' + json.dumps(row))
    m.close()
    if p47_max_dev > P47_TOL:
        raise RuntimeError(f'P4347 cross-phase anchor FAIL '
                           f'disagree={p47_max_dev}')

    # ---- destruction-regime analysis (gamma>=4 arms + rand_c8) ----
    destr_keys = [f'ax{jstar}{s}_g{g}' for s in ('+', '-')
                  for g in DESTR_G] + ['rand_c8']
    all_am = []
    per_arm = []
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        for key in destr_keys:
            am = raw_store[f'{si}:{key}_am'].astype(np.int64)
            all_am.append(am[valid])
            hist = np.bincount(am[valid], minlength=3)
            per_arm.append(dict(step=si, arm=key, n=int(valid.sum()),
                                hist=[int(x) for x in hist],
                                own=round(float((am == kd)[valid].mean()),
                                          4)))
    pool = np.concatenate(all_am)
    hist_pool = np.bincount(pool, minlength=3)
    stat_u, p_u = hist_chi2(hist_pool)
    frac_pool = hist_pool / hist_pool.sum()
    effect = float(frac_pool.max() - 1.0 / 3.0)
    g_uniform = (p_u >= 0.01) or (effect < EFFECT_MIN)
    unif_verdict = 'UNIFORM_DESTRUCTION' if g_uniform \
        else 'STRUCTURED_DESTRUCTION'

    # attractor gate: triple (+g8, -g8, rand_c8) agreement
    tri_same, tri_exp = [], []
    for si in range(1, 5):
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        a = raw_store[f'{si}:ax{jstar}+_g8.0_am'].astype(np.int64)
        b = raw_store[f'{si}:ax{jstar}-_g8.0_am'].astype(np.int64)
        c = raw_store[f'{si}:rand_c8_am'].astype(np.int64)
        tri_same.append(triple_agree(a, b, c, valid))
        tri_exp.append(indep_expect(a, b, c, valid))
    obs_cons = float(np.mean(tri_same))
    exp_cons = float(np.mean(tri_exp))
    if obs_cons >= exp_cons + CONS_SAME:
        cons_verdict = 'SINGLE_ATTRACTOR'
    elif abs(obs_cons - exp_cons) < CONS_INDEP:
        cons_verdict = 'INDEPENDENT_RANDOM'
    else:
        cons_verdict = 'PARTIAL_SHARED'

    verdict = f'DESTR_{unif_verdict.split("_")[0]}_{cons_verdict.split("_")[0]}'

    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               main_axis=jstar, d0med_ref=D0MED_REF[model],
               gate=dict(
                   a0_max_dev=a0_max_dev,
                   p47_max_disagree=round(p47_max_dev, 4),
                   pool_hist=[int(x) for x in hist_pool],
                   pool_frac=[round(float(x), 4) for x in frac_pool],
                   chi2_stat=round(stat_u, 3), chi2_p=p_u,
                   effect=round(effect, 4),
                   g_uniform=bool(g_uniform),
                   unif_verdict=unif_verdict,
                   cons_obs=round(obs_cons, 4),
                   cons_exp=round(exp_cons, 4),
                   cons_verdict=cons_verdict,
                   per_arm=per_arm,
                   steps={str(k): v for k, v in steps_tab.items()}))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd,
                        **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} uniform={unif_verdict} '
        f'effect={effect:.4f} cons_obs={obs_cons:.4f} '
        f'cons_exp={exp_cons:.4f}')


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
