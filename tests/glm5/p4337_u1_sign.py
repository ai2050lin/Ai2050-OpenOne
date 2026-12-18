# P4337 — U_F3-u1 轴反作用机制定位（PREREG v1, 2026-12-16 20:45 冻结）
# 零重采：P4327 冻结末位态 + P4322 U_F3 + lm_head 读出。判据见 PREREG §4。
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
import p4330_uf3_decay as P30    # noqa: E402
import p4322_f3_subspace as P22  # noqa: E402
import p4314_m2_subspace_race as P14  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4337_u1_sign')
P27_RES = os.path.join(HERE, 'result', 'p4327_blind5')
P22_RES = P22.RES
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4337_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
G_SIGN = 0.10
RAND_LEVEL = 0.01
SCHED = [('u1', [0], [-2.0, -1.0, 1.0, 2.0]), ('u2', [1], [-1.0, 1.0])]
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    _a, _b, ks, kd, _i = P30.ks_kd_arrays()
    assert len(ks) == 780 and len(kd) == 780
    assert (G_SIGN, RAND_LEVEL) == (0.10, 0.01)
    assert P30.FRAMES == ['H1', 'H2', 'H3', 'H4', 'H5']
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(P27_RES, f'states_{mdl}.npz'))
    assert os.path.exists(os.path.join(P22_RES, 'raw_gemma.npz'))
    # trap: s=0 injection is bitwise identity; s=±1 flips sign of the addend
    rng = np.random.default_rng(3)
    Hr = rng.standard_normal((4, 8))
    D = rng.standard_normal((4, 8))
    u = np.linalg.svd(D, full_matrices=False)[2][0]
    add = np.outer(D @ u, u)
    assert np.array_equal(Hr + 0.0 * add, Hr)
    assert np.allclose((Hr + add) - (Hr - add), 2 * add)
    log('selftest PASS')


def main(model):
    _a, _b, ks, kd, _i = P30.ks_kd_arrays()
    nl = P19.LAYERS_BY_MODEL[model]
    assert nl >= 1
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]

    z = np.load(os.path.join(P27_RES, f'states_{model}.npz'))
    U = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    nf = 156
    nfz = len(P30.FRAMES)
    Hr_flat, D_flat = [], []
    for nm in P30.FRAMES:
        Hr = z[f'Hr_{nm}'].astype(np.float64)
        Hd = z[f'Hd_{nm}'].astype(np.float64)
        Hr_flat.append(Hr)
        D_flat.append(Hd - Hr)
    Hr_flat = np.concatenate(Hr_flat, 0)
    D_flat = np.concatenate(D_flat, 0)
    assert Hr_flat.shape[0] == nf * nfz

    # readout alignment (registration, no forward): (3cls, 3ax)
    Wc = m.model.lm_head.weight[tok_ids, :].detach()\
        .float().cpu().numpy().astype(np.float64)
    align = (Wc @ U.T).tolist()
    log(f'readout alignment cls x axes: '
        f'{np.round(np.array(align), 4).tolist()}')

    arms = {}
    base = P19.cls_logits_batch(m, Hr_flat.astype(np.float32), tok_ids)
    for an, ax_list, scales in SCHED:
        u = U[ax_list]                      # (k,W)
        proj = D_flat @ u.T                 # (N,k)
        for s in scales:
            Hp = Hr_flat + s * (proj @ u)
            arms[f'{an}@{s:+.0f}'] = P19.cls_logits_batch(
                m, Hp.astype(np.float32), tok_ids)
            log(f'arm {an}@{s:+.0f} done')
    m.close()

    valid = np.argmax(base, axis=1) == ks
    log(f'valid per frame: {[int(valid[i*nf:(i+1)*nf].sum()) for i in range(nfz)]}')
    table = {}
    for an, v in arms.items():
        per = []
        for i in range(nfz):
            sl = slice(i * nf, (i + 1) * nf)
            msk = valid[sl]
            per.append(round(float(
                (np.argmax(v[sl], axis=1) == kd[sl])[msk].mean()), 4))
        table[an] = per
        log(f'  {an}: {per}')

    def best(an, negative):
        ss = [s for _ax, _l, sc in SCHED if _ax == an
              for s in sc if (s < 0) == negative]
        return [max(table[f'{an}@{s:+.0f}'][i] for s in ss)
                for i in range(nfz)]

    h2_pos, h2_neg = best('u1', False)[1], best('u1', True)[1]
    h13_pos = max(best('u1', False)[0], best('u1', False)[2])
    h13_neg = max(best('u1', True)[0], best('u1', True)[2])
    g_sign = (h2_neg - h2_pos >= G_SIGN) and (h13_pos - h13_neg >= G_SIGN)
    u1_all = [x for k, v in table.items() if k.startswith('u1@') for x in v]
    if g_sign:
        verdict = 'AXIS_SIGN_FRAME_DEPENDENT'
    elif max(u1_all) <= RAND_LEVEL:
        verdict = 'INERT_CARRIER'
    else:
        neg_better = sum(1 for i in range(nfz)
                         if best('u1', True)[i] > best('u1', False)[i])
        verdict = 'STABLE_ANTIALIGN' if neg_better >= 3 else 'PARTIAL'
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(G_SIGN=G_SIGN, RAND_LEVEL=RAND_LEVEL,
                         h2_pos=h2_pos, h2_neg=h2_neg,
                         h13_pos=h13_pos, h13_neg=h13_neg,
                         g_sign=bool(g_sign)),
               table=table, readout_alignment_cls_x_axes=align)
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        prereg_sha=PREREG_SHA,
                        **{f'mg_{k}': v.astype(np.float32)
                           for k, v in arms.items()})
    log(f'raw saved {model}')
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    ap.add_argument('--model', default='gemma', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
