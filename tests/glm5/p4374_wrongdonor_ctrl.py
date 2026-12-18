# P4374 — 错类 donor 重放的内容身份对照（PREREG v1, 2026-12-16 22:44 冻结）
# GPU 小：wrong/samed donor 臂 + P4371 fullD 位级锚。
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

RES = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P38_RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40_RES = os.path.join(HERE, 'result', 'p4340_src_dm')
P42_RES = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P71_RES = os.path.join(HERE, 'result', 'p4371_dose_synth_decomp')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4374_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)

G_ANCH = 0.02
G_MAIN = 0.6
G_SAMED_LO = 0.35
P71_FD_REF = {'qwen': 0.9895, 'gemma': 0.4593}
CLS_WORDS = ['水果', '动物', '家电']
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def donor_pairs(kd):
    """Deterministic wrong/same-class donor index arrays."""
    n = len(kd)
    wrong = np.full(n, -1, dtype=np.int64)
    samed = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        for step in range(1, n):
            j = (i + step) % n
            if kd[j] != kd[i]:
                wrong[i] = j
                break
        for step in range(1, n):
            j = (i + step) % n
            if kd[j] == kd[i]:
                samed[i] = j
                break
    assert (wrong >= 0).all() and (samed >= 0).all()
    assert (wrong != np.arange(n)).all() and (samed != np.arange(n)).all()
    return wrong, samed


def selftest():
    assert G_ANCH == 0.02 and G_MAIN == 0.6 and G_SAMED_LO == 0.35
    # trap-1: donor pairing determinism & class constraints
    kd = np.array([0, 0, 1, 1, 2, 2])
    wrong, samed = donor_pairs(kd)
    for i in range(len(kd)):
        assert kd[wrong[i]] != kd[i] and kd[samed[i]] == kd[i]
        assert wrong[i] != i and samed[i] != i
    # trap-2: injection row mapping identity (toy)
    rng = np.random.default_rng(14)
    Hr = rng.standard_normal((6, 8))
    D = rng.standard_normal((6, 8))
    lam = rng.uniform(0.5, 2.0, 6)
    jmap = np.array([2, 0, 5, 1, 3, 4])
    Hp = Hr + lam[:, None] * D[jmap]
    for i in range(6):
        assert np.abs(Hp[i] - (Hr[i] + lam[i] * D[jmap[i]])).max() < 1e-12
    # trap-3: spec algebra
    am = np.array([0, 1, 2, 1])
    kd = np.array([1, 1, 1, 1])
    kdj = np.array([2, 2, 2, 2])
    ks = np.array([0, 0, 0, 0])
    valid = np.array([True, True, True, False])
    n = int(valid.sum())
    f_kd = float((am[valid] == kd[valid]).sum()) / n
    f_dj = float((am[valid] == kdj[valid]).sum()) / n
    f_ks = float((am[valid] == ks[valid]).sum()) / n
    assert abs(f_kd - 1 / 3) < 1e-12 and abs(f_dj - 1 / 3) < 1e-12
    assert abs(f_ks - 1 / 3) < 1e-12
    assert abs((1 - f_kd - f_dj - f_ks) - 0.0) < 1e-12
    # trap-4: P4371 fullD_c1 anchor recompute from raw
    for mdl, ref in P71_FD_REF.items():
        z = np.load(os.path.join(P71_RES, f'raw_{mdl}.npz'))
        raw40 = np.load(os.path.join(P40_RES, f'raw_{mdl}.npz'))
        kd = raw40['kd'].astype(np.int64)
        num, den = 0.0, 0
        for si in range(1, 5):
            am = z[f'{si}:fullD_c1_am'].astype(np.int64)
            base = np.load(os.path.join(
                P42_RES, f'base_{mdl}_step{si}.npz'))['base']
            valid = np.argmax(base.astype(np.float64), axis=1) == \
                raw40['ks'].astype(np.int64)
            num += float((am == kd)[valid].sum())
            den += int(valid.sum())
        assert abs(num / den - ref) < 5e-4, (mdl, num / den)
    log('selftest PASS')


def main(model):
    np.random.seed(4374)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _Uc = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40_RES, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    wrong, samed = donor_pairs(kd)
    lam_all, D_all, Hr_all = {}, {}, {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38_RES, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        D = z['Hd'].astype(np.float64) - Hr
        z0 = np.load(os.path.join(P38_RES, f'states_{model}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D0 @ U_src.T, axis=1)
        ds = np.linalg.norm(D @ U_src.T, axis=1)
        lam_all[si] = np.where(ds > 1e-8, d0 / np.maximum(ds, 1e-8), 1.0)
        D_all[si] = D
        Hr_all[si] = Hr

    tok_ids = [__import__('p4314_m2_subspace_race', fromlist=['x'])
               .CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    raw_store, steps_tab = {}, {}
    anch_dev = 0.0
    p71 = np.load(os.path.join(P71_RES, f'raw_{model}.npz'))
    for si in range(1, 5):
        Hr = Hr_all[si]
        D = D_all[si]
        lam = lam_all[si]
        base = np.load(os.path.join(
            P42_RES, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        row = {'n_valid': int(valid.sum())}

        def run(arm, Hp):
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            am = np.argmax(lg, axis=1)
            raw_store[f'{si}:{arm}_am'] = am.astype(np.int8)
            raw_store[f'{si}:{arm}_logits'] = lg.astype(np.float32)
            return am

        am_fd = run('fullD_c1', Hr + lam[:, None] * D)
        a71 = p71[f'{si}:fullD_c1_am'].astype(np.int64)
        anch_dev = max(anch_dev, float((am_fd[valid] != a71[valid]).mean()))
        am_wr = run('wrong_c1', Hr + lam[:, None] * D[wrong])
        am_sd = run('samed_c1', Hr + lam[:, None] * D[samed])
        n = int(valid.sum())

        def fracs(am):
            return dict(
                own_kd=round(float((am[valid] == kd[valid]).sum()) / n, 4),
                donor_kd=round(float(
                    (am[valid] == kd[wrong][valid]).sum()) / n, 4),
                own_ks=round(float((am[valid] == ks[valid]).sum()) / n, 4))

        row['fullD_c1'] = fracs(am_fd)
        row['wrong_c1'] = fracs(am_wr)
        row['samed_c1'] = fracs(am_sd)
        row['samed_own_kd'] = row['samed_c1']['own_kd']
        steps_tab[si] = row
        log(f'step {si}: ' + json.dumps(row))
    m.close()
    if anch_dev > G_ANCH:
        raise RuntimeError(f'P4371 fullD anchor FAIL dev={anch_dev}')

    # ---- pooled gates ----
    def pooled(key, sub):
        num, den = 0.0, 0
        for si in range(1, 5):
            base = np.load(os.path.join(
                P42_RES, f'base_{model}_step{si}.npz'))['base']
            valid = np.argmax(base.astype(np.float64), axis=1) == ks
            row = steps_tab[si][key]
            n = int(valid.sum())
            num += row[sub] * n
            den += n
        return num / den

    w_own = pooled('wrong_c1', 'own_kd')
    w_donor = pooled('wrong_c1', 'donor_kd')
    w_ks = pooled('wrong_c1', 'own_ks')
    s_own = pooled('samed_c1', 'own_kd')
    if w_donor >= G_MAIN:
        tag = 'CONTENT_IDENTITY'
    elif w_own >= G_MAIN:
        tag = 'RECIPIENT_STRUCTURE'
    else:
        tag = 'SCATTER_DESTROYED'
    samed_tag = ('CLASS_CONTENT_SUFFICIENT' if s_own >= G_MAIN
                 else ('MIXED' if s_own >= G_SAMED_LO
                       else 'ROW_IDENTITY_NEEDED'))
    verdict = f'{tag}|{samed_tag}'
    report = dict(
        prereg_sha=PREREG_SHA, model=model, verdict=verdict,
        gate=dict(
            anch71_dev=round(anch_dev, 6),
            wrong_own_kd=round(w_own, 4), wrong_donor_kd=round(w_donor, 4),
            wrong_own_ks=round(w_ks, 4), samed_own_kd=round(s_own, 4),
            fullD_own_kd=P71_FD_REF[model]),
        steps=steps_tab)
    json.dump(report, open(os.path.join(
        RES, f'report_{model}.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        ks=ks, kd=kd, wrong=wrong, samed=samed,
                        **raw_store)
    log(f'VERDICT {model} = {verdict} w_own={w_own:.4f} '
        f'w_donor={w_donor:.4f} s_own={s_own:.4f} anch={anch_dev:.4f}')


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
