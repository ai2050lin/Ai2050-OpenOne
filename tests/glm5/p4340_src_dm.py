# P4340 — src 剂量匹配臂（PREREG v1, 2026-12-16 21:01 冻结）
# P4338 生成态 src 死亡的剂量混杂闭合：逐行剂量匹配 + 剂量阶梯 + f3_dm 同构。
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
import p4322_f3_subspace as P22  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P22_RES = P22.RES
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4340_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
LAMBDAS = [1, 2, 4, 8]
F3_CS = [1, 4]
G0 = 0.60
G0_TOL = 0.02
G_RAND = 0.15
MS_DEAD = 0.10
MS_LIMITED = 0.30
F3_GAIN = 0.10
F3_INERT = 0.02
REPRO_TOL = 0.02
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float('nan')


def selftest():
    rng = np.random.default_rng(7)
    Hr = rng.standard_normal((5, 16))
    D = rng.standard_normal((5, 16)) * 3.0
    U = np.linalg.svd(rng.standard_normal((3, 16)), full_matrices=False)[2]
    proj = D @ U.T
    lam = np.array([2.0, 4.0, 8.0, 16.0, 32.0])
    # scaled patch preserves orthogonality and scales projection by lam
    Hp = Hr + (lam[:, None] * proj) @ U
    got = (Hp - Hr) @ U.T
    assert np.allclose(got, lam[:, None] * proj, atol=1e-10), 'scale identity'
    # dose-match identity: coef = d0/ds gives per-row proj norm == d0
    ds = np.linalg.norm(proj, axis=1)
    d0 = ds * np.array([0.5, 2.0, 1.0, 3.0, 0.25])
    coef = d0 / ds
    assert np.allclose(np.linalg.norm(coef[:, None] * proj, axis=1), d0,
                       atol=1e-10), 'dose-match identity'
    # spearman sanity
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) > 0.99
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) < -0.99
    assert (G0, G0_TOL, G_RAND, MS_DEAD, MS_LIMITED) == \
        (0.60, 0.02, 0.15, 0.10, 0.30)
    assert LAMBDAS == [1, 2, 4, 8] and F3_CS == [1, 4]
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz')), (mdl, si)
        assert os.path.exists(os.path.join(P38_RES, f'report_{mdl}.json'))
        assert os.path.exists(os.path.join(P22_RES, f'raw_{mdl}.npz'))
    log('selftest PASS')


def flip_stats(lg, kd, valid):
    return float((np.argmax(lg, axis=1) == kd)[valid].mean())


def main(model):
    np.random.seed(4340)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    rep38 = json.load(open(os.path.join(P38_RES, f'report_{model}.json')))

    rows = []
    ents = P19.new_entities()
    for ks in P19.CLS_WORDS:
        for kd in P19.CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                rows.append((ks, kd, e))
    assert len(rows) == 156 and rows[0] == ('水果', '动物', ents[0][2])
    ks_idx = {w: i for i, w in enumerate(P19.CLS_WORDS)}
    ks = np.array([ks_idx[r[0]] for r in rows])
    kd = np.array([ks_idx[r[1]] for r in rows])

    Hrs, Hds = {}, {}
    for si in range(5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hrs[si] = z['Hr'].astype(np.float64)
        Hds[si] = z['Hd'].astype(np.float64)
    D0 = Hds[0] - Hrs[0]
    d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
    d0f = np.linalg.norm(D0 @ U_f3.T, axis=1)
    log(f'step0 dose med src={np.median(d0):.2f} '
        f'(p4338 {rep38["dose_src"]["0"]}) f3={np.median(d0f):.2f}')

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    steps, raw_store = {}, {}
    for si in range(5):
        Hr, Hd = Hrs[si], Hds[si]
        D = Hd - Hr
        base = P19.cls_logits_batch(m, Hr.astype(np.float32), tok_ids)
        valid = np.argmax(base, axis=1) == ks
        row = dict(n_valid=int(valid.sum()), base_med=round(float(
            np.median(base[np.arange(156), ks])), 3))
        ds = np.linalg.norm(D @ U_src.T, axis=1)
        df = np.linalg.norm(D @ U_f3.T, axis=1)
        lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        lamf = np.where(df > 1e-8, d0f / np.maximum(df, 1e-8), 1.0)
        proj_s = D @ U_src.T
        proj_f = D @ U_f3.T
        arms = {}
        # natural src (P4338 reproduction anchor)
        arms['src_nat'] = Hr + proj_s @ U_src
        for c in LAMBDAS:
            arms[f'src_dm_c{c}'] = Hr + ((c * lam)[:, None] * proj_s) @ U_src
        for c in F3_CS:
            arms[f'f3_dm_c{c}'] = Hr + ((c * lamf)[:, None] * proj_f) @ U_f3
        # natural f3 for gain comparison
        arms['f3_nat'] = Hr + proj_f @ U_f3
        if si >= 1:
            Q = P19.orthonormal_rows(np.random.default_rng(
                4340 + si).standard_normal((3, Hr.shape[1])))
            arms['rand_dm_c4'] = Hr + ((4 * lam)[:, None] * (D @ Q.T)) @ Q
        for an, Hp in arms.items():
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            row[f'flip_{an}'] = round(flip_stats(lg, kd, valid), 4)
            fv = np.where(valid, np.argmax(lg, axis=1) == kd, np.nan)
            raw_store[f'{si}:{an}'] = fv.astype(np.float32)
        row['dose_dm_med'] = round(float(np.median(
            np.linalg.norm(lam[:, None] * proj_s, axis=1))), 2)
        row['dose_nat_med'] = round(float(np.median(ds)), 2)
        steps[si] = row
        log(f'step {si}: {row}')
    m.close()

    # gates
    g0_dev = abs(steps[0]['flip_src_nat']
                 - rep38['steps']['0']['flip_src'])
    repro_devs = {si: abs(steps[si]['flip_src_nat']
                          - rep38['steps'][str(si)]['flip_src'])
                  for si in range(5)}
    g0_ok = steps[0]['flip_src_nat'] >= G0 and g0_dev < G0_TOL
    repro_ok = all(v < REPRO_TOL for v in repro_devs.values())
    rand_max = max(steps[si].get('flip_rand_dm_c4', 0.0)
                   for si in range(1, 5))
    g_rand = rand_max < G_RAND
    resp_rho = {si: round(spearman(
        np.log(np.array(LAMBDAS, dtype=np.float64)),
        [steps[si][f'flip_src_dm_c{c}'] for c in LAMBDAS]), 3)
        for si in range(1, 5)}
    c1 = np.mean([steps[si]['flip_src_dm_c1'] for si in range(1, 5)])
    c8 = np.mean([steps[si]['flip_src_dm_c8'] for si in range(1, 5)])
    g_resp = all(v >= 0 for v in resp_rho.values()) and c8 > c1
    ms = float(np.mean([steps[si]['flip_src_dm_c1'] for si in range(1, 5)]))
    f3_gain = float(np.mean([steps[si]['flip_f3_dm_c1']
                             - steps[si]['flip_f3_nat']
                             for si in range(1, 5)]))
    if not g0_ok or not repro_ok:
        verdict = 'ANCHOR_FAIL'
    elif not g_rand:
        verdict = 'RAND_FORCING_DOWNGRADE'
    elif ms >= MS_LIMITED:
        verdict = 'SRC_DOSE_LIMITED'
    elif ms < MS_DEAD:
        verdict = 'SRC_GEOMETRY_SWITCH_CONFIRMED'
    else:
        verdict = 'PARTIAL_DOSE_MIXED'
    f3_flag = ('F3_DOSE_GAIN' if f3_gain >= F3_GAIN
               else 'F3_DOSE_INERT' if f3_gain < F3_INERT else 'F3_MIXED')
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               f3_flag=f3_flag,
               gate=dict(G0=G0, G0_TOL=G0_TOL, G_RAND=G_RAND,
                         MS_DEAD=MS_DEAD, MS_LIMITED=MS_LIMITED,
                         g0_ok=bool(g0_ok), g0_dev=round(g0_dev, 4),
                         repro_ok=bool(repro_ok),
                         repro_devs={str(k): round(v, 4)
                                     for k, v in repro_devs.items()},
                         rand_max=round(rand_max, 4), g_rand=bool(g_rand),
                         resp_rho=resp_rho, c1=round(c1, 4),
                         c8=round(c8, 8), g_resp=bool(g_resp),
                         ms=round(ms, 4), f3_gain=round(f3_gain, 4)))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd, **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} f3={f3_flag}')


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
