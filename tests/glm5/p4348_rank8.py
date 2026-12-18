# P4348 — U_src rank 敏感性（PREREG v1, 2026-12-16 21:26 冻结）
# top-8 剂量匹配臂对照 top-3（P4340 同构），闭合截断混杂。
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

RES = os.path.join(HERE, 'result', 'p4348_rank8')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4348_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
LAMBDAS = [1, 2, 4, 8]
RANK = 8
G_RAND = 0.15
ANCHOR_TOL = 0.05
GAIN = 0.15
SUFF = 0.10
MS3 = {'qwen': 0.2176, 'gemma': 0.2297}
C8_3 = {'qwen': 0.777125, 'gemma': 0.640875}
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    assert LAMBDAS == [1, 2, 4, 8] and RANK == 8
    assert (G_RAND, ANCHOR_TOL, GAIN, SUFF) == (0.15, 0.05, 0.15, 0.10)
    rng = np.random.default_rng(29)
    D = rng.standard_normal((20, 16))
    U8 = np.linalg.svd(D, full_matrices=False)[2][:8]
    assert U8.shape == (8, 16)
    proj = D @ U8.T
    lam = np.abs(rng.standard_normal(20)) + 0.5
    got = (lam[:, None] * proj) @ U8
    assert np.allclose(got @ U8.T, lam[:, None] * proj, atol=1e-9)
    assert MS3['qwen'] > 0 and MS3['gemma'] > 0
    for mdl in ('qwen', 'gemma'):
        for si in range(5):
            assert os.path.exists(os.path.join(
                P38_RES, f'states_{mdl}_step{si}.npz'))
            assert os.path.exists(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))
        assert os.path.exists(os.path.join(P40_RES, f'raw_{mdl}.npz'))
    log('selftest PASS')


def main(model):
    np.random.seed(4348)
    rows = []
    ents = P19.new_entities()
    for ksw in P19.CLS_WORDS:
        for kdw in P19.CLS_WORDS:
            if kdw == ksw:
                continue
            for _d, _c, e in ents:
                rows.append((ksw, kdw, e))
    assert len(rows) == 156 and rows[0] == ('水果', '动物', ents[0][2])
    ks_idx = {w: i for i, w in enumerate(P19.CLS_WORDS)}
    ks = np.array([ks_idx[r[0]] for r in rows])
    kd = np.array([ks_idx[r[1]] for r in rows])

    z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
    D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
    U8 = np.linalg.svd(D0, full_matrices=False)[2][:RANK]
    d0 = np.linalg.norm(D0 @ U8.T, axis=1)
    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w2] for w2 in P19.CLS_WORDS]

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    steps, raw_store = {}, {}
    rand_max = 0.0
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr, Hd = z['Hr'].astype(np.float64), z['Hd'].astype(np.float64)
        D = Hd - Hr
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base'].astype(np.float64)
        valid = np.argmax(base, axis=1) == ks
        ds = np.linalg.norm(D @ U8.T, axis=1)
        lam = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        proj = D @ U8.T
        row = dict(n_valid=int(valid.sum()), dose_dm_med=round(float(
            np.median(np.linalg.norm(lam[:, None] * proj, axis=1))), 2))
        for c in LAMBDAS:
            Hp = Hr + ((c * lam)[:, None] * proj) @ U8
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            fv = np.where(valid, np.argmax(lg, axis=1) == kd, np.nan)
            row[f'flip_u8_dm_c{c}'] = round(float(np.nanmean(fv)), 4)
            raw_store[f'{si}:u8_dm_c{c}'] = fv.astype(np.float32)
        Q = P19.orthonormal_rows(np.random.default_rng(
            4348 + si).standard_normal((3, Hr.shape[1])))
        Hp = Hr + ((4 * lam)[:, None] * (D @ Q.T)) @ Q
        lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
        fv = np.where(valid, np.argmax(lg, axis=1) == kd, np.nan)
        row['flip_rand_dm_c4'] = round(float(np.nanmean(fv)), 4)
        raw_store[f'{si}:rand_dm_c4'] = fv.astype(np.float32)
        rand_max = max(rand_max, row['flip_rand_dm_c4'])
        steps[si] = row
        log(f'step {si}: {row}')
    m.close()

    ms8 = float(np.mean([steps[si]['flip_u8_dm_c1'] for si in range(1, 5)]))
    c8_8 = float(np.mean([steps[si]['flip_u8_dm_c8'] for si in range(1, 5)]))
    g_rand = rand_max < G_RAND
    if not g_rand:
        verdict = 'RAND_FORCING_DOWNGRADE'
    elif ms8 >= MS3[model] + GAIN:
        verdict = 'RANK8_GAIN'
    elif abs(ms8 - MS3[model]) < SUFF:
        verdict = 'RANK3_SUFFICIENT'
    else:
        verdict = 'PARTIAL_RANK'
    U_src, _Uc = P19.source_subspaces(model, P19.LAYERS_BY_MODEL[model] - 1)
    cos8 = np.linalg.svd(U8[:3] @ U_src.T, compute_uv=False)
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(RANK=RANK, G_RAND=G_RAND, GAIN=GAIN, SUFF=SUFF,
                         ms3_ref=MS3[model], c8_3_ref=C8_3[model],
                         rand_max=round(rand_max, 4),
                         g_rand=bool(g_rand), ms8=round(ms8, 4),
                         c8_8=round(c8_8, 4),
                         d0_med8=round(float(np.median(d0)), 2),
                         crossgram_u8u3=[round(float(v), 3)
                                         for v in cos8],
                         steps={str(k): v for k, v in steps.items()}))
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA, ks=ks, kd=kd, **raw_store)
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    log(f'VERDICT {model} = {verdict} ms8={ms8} c8={c8_8}')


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
