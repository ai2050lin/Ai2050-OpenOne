# P4347 — 纯合成固定主轴剂量扫描（PREREG v1, 2026-12-16 21:23 冻结）
# 分离 D 构成 vs 状态语境：固定主轴 ± 双符号剂量阶梯（完全不用 D）。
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

RES = os.path.join(HERE, 'result', 'p4347_synth_axis')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P46_RES = os.path.join(HERE, 'result', 'p4346_axis_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4347_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
GS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
RAND_CS = [4.0, 8.0]
G_RAND = 0.15
G_SIGN = 0.20
CTX_INTACT = 0.60
CTX_BLUNTED = 0.30
MAIN_AXIS = {'qwen': 0, 'gemma': 1}
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    assert (GS, RAND_CS, G_RAND, G_SIGN, CTX_INTACT, CTX_BLUNTED) == \
        ([0.25, 0.5, 1.0, 2.0, 4.0, 8.0], [4.0, 8.0], 0.15, 0.20, 0.60,
         0.30)
    assert MAIN_AXIS == {'qwen': 0, 'gemma': 1}
    rng = np.random.default_rng(3)
    Hr = rng.standard_normal((4, 8))
    w = Hr[0] / np.linalg.norm(Hr[0])
    Hp = Hr + (2.0 * 100.0) * w
    assert np.allclose(np.linalg.norm(Hp[0] - Hr[0]), 200.0)
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        assert os.path.exists(os.path.join(P46_RES, f'report_{mdl}.json'))
    # main axis frozen rule check against P4346 reports
    for mdl, ax_exp in MAIN_AXIS.items():
        rep = json.load(open(os.path.join(P46_RES, f'report_{mdl}.json')))
        af = rep['gate']['axis_flip_c1']
        assert int(max(af, key=lambda j: af[j])) == ax_exp, (mdl, af)
    log('selftest PASS')


def main(model):
    np.random.seed(4347)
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
    assert len(rows) == 156 and rows[0] == ('水果', '动物', ents[0][2])

    # dose anchor: recompute step0 matched-dose median, compare with
    # P4340 dose_dm_med (frozen reference per model from P4340 step rows)
    z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
    D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
    d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
    ref = 733.93 if model == 'qwen' else 12283.86
    assert abs(d0_med - ref) / ref < 0.01, (d0_med, ref)

    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w2] for w2 in P19.CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    steps_tab, raw_store = {}, {}
    rand_flip_max = 0.0
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        row = {}
        for sname, sign in (('+', 1.0), ('-', -1.0)):
            for g in GS:
                Hp = Hr + sign * g * d0_med * w
                lg = P19.cls_logits_batch(m, Hp.astype(np.float32),
                                          tok_ids)
                fv = np.where(valid, np.argmax(lg, axis=1) == kd, np.nan)
                key = f'{si}:{sname}_g{g}'
                row[f'flip_ax{jstar}{sname}_g{g}'] = \
                    round(float(np.nanmean(fv)), 4)
                raw_store[key] = fv.astype(np.float32)
        rng = np.random.default_rng(4347 + si)
        Q = P19.orthonormal_rows(rng.standard_normal((3, Hr.shape[1])))
        u = Q[0] / np.linalg.norm(Q[0])
        for c in RAND_CS:
            Hp = Hr + (c * d0_med) * u
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            fv = np.where(valid, np.argmax(lg, axis=1) == kd, np.nan)
            row[f'flip_rand_c{int(c)}'] = round(float(np.nanmean(fv)), 4)
            raw_store[f'{si}:rand_c{int(c)}'] = fv.astype(np.float32)
            rand_flip_max = max(rand_flip_max, float(np.nanmean(fv)))
        steps_tab[si] = row
        log(f'step {si}: ' + ' '.join(f'{k}={v}' for k, v in row.items()))
    m.close()

    g_rand = rand_flip_max < G_RAND
    best_p = {si: max(steps_tab[si][f'flip_ax{jstar}+_g{g}'] for g in GS)
              for si in range(1, 5)}
    best_m = {si: max(steps_tab[si][f'flip_ax{jstar}-_g{g}'] for g in GS)
              for si in range(1, 5)}
    flipmax_p = float(np.mean(list(best_p.values())))
    flipmax_m = float(np.mean(list(best_m.values())))
    g_sign = (flipmax_p - flipmax_m) >= G_SIGN
    if not g_rand:
        verdict = 'RAND_FORCING_DOWNGRADE'
    elif flipmax_p >= CTX_INTACT:
        verdict = 'CONTEXT_INTACT'
    elif flipmax_p < CTX_BLUNTED:
        verdict = 'CONTEXT_BLUNTED'
    else:
        verdict = 'CONTEXT_PARTIAL'
    gstar = {si: GS[int(np.argmax(
        [steps_tab[si][f'flip_ax{jstar}+_g{g}'] for g in GS]))]
        for si in range(1, 5)}
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               main_axis=jstar, d0_med=round(d0_med, 2),
               gate=dict(G_RAND=G_RAND, G_SIGN=G_SIGN,
                         CTX_INTACT=CTX_INTACT, CTX_BLUNTED=CTX_BLUNTED,
                         rand_max=round(rand_flip_max, 4),
                         g_rand=bool(g_rand),
                         flipmax_p=round(flipmax_p, 4),
                         flipmax_m=round(flipmax_m, 4),
                         g_sign=bool(g_sign),
                         gstar_p=gstar,
                         steps={str(k): v for k, v in steps_tab.items()}))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd, **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} flipmax_p={flipmax_p} '
        f'flipmax_m={flipmax_m} rand={rand_flip_max}')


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
