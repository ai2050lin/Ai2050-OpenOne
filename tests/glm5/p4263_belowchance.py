"""P4263: gemma below-chance acc after top-1 direction removal - mechanism
triage (zero GPU; P4256 G-R1 anomaly).

Pipeline verbatim P4256: P84 material, folds arange(f,216,5), y_perms
seed 4256, P4111.ridge_dual_cv/w fixed lambda. Diagnostics D0-D5 per
PREREG: fold decomposition, anti-aligned refit, random-direction control,
lambda sensitivity, residual null position.
"""
import json
import os
import sys
import time

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p4111_t15xmodel as P111                            # noqa: E402
import p4108_gcarr as P8108                               # noqa: E402
import p4256_t15_strip as P56                             # noqa: E402
import p4084_qwrite as P84                                # noqa: E402

RES = 'tests/glm5/result/p4263_belowchance'
LAYERS = (24, 28, 34)
SEED_RAND = 4263
N_PERM = 200
LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0)
T0 = time.time()


def log(m):
    print(f'[{time.time() - T0:5.0f}s] {m}', flush=True)


def main():
    os.makedirs(RES, exist_ok=True)
    m84, keys84, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    cond = np.where(P8108.cond_from_keys(keys84), 1.0, -1.0)
    y = cond
    n = len(keys84)
    folds = [np.arange(f, n, P111.N_FOLD) for f in range(P111.N_FOLD)]
    rng0 = np.random.default_rng(4256)
    y_perms = [rng0.permutation(y) for _ in range(P56.N_PERM_CV)]
    st = np.load('tests/glm5/result/p4020_cone_src/'
                 'states_all_layers.npy', mmap_mode='r')
    # P4256 MODELS[2] = gemma uses same frozen file? verify via its MODELS
    rel = [r for mk, r, _t in P56.MODELS if mk == 'gemma4'][0]
    st = np.load(os.path.join('tests/glm5/result', rel), mmap_mode='r')
    log(f'states {st.shape} ({rel})')
    prev = json.load(open('tests/glm5/result/p4256_t15_strip/'
                          'report_main.json', encoding='utf-8'))
    gkeys = sorted(int(k) for k in prev['gemma4']['G_R1']['layers'])
    LAYERS = (gkeys[0], gkeys[len(gkeys) // 2], gkeys[-1])
    log(f'layers from P4256 report: {LAYERS}')
    rep = {}
    for L in LAYERS:
        X = np.asarray(st[L], dtype=np.float64)
        accs0 = P111.ridge_dual_cv(X, [y] + y_perms, folds)
        w = P111.ridge_dual_w(X, y)
        wv = w / (np.linalg.norm(w) + 1e-12)
        Xp = X - np.outer(X @ wv, wv)
        res_norm = float(np.linalg.norm(Xp @ wv))
        accs1 = P111.ridge_dual_cv(Xp, [y] + y_perms, folds)
        # D0 repro
        pr = prev['gemma4']['G_R1']['layers'][str(L)]
        d0 = dict(acc_before=round(float(accs0[0]), 4),
                  acc_after=round(float(accs1[0]), 4),
                  dev_before=round(abs(float(accs0[0]) - pr['acc_before']), 4),
                  dev_after=round(abs(float(accs1[0]) - pr['acc_after']), 4))
        # D1 per-fold acc_after
        fold_accs = []
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            a = P111.ridge_dual_cv(Xp, [y], folds=[te])[0]
            fold_accs.append(round(float(a), 4))
        # D2 anti-aligned refit
        wp = P111.ridge_dual_w(Xp, y)
        wvp = wp / (np.linalg.norm(wp) + 1e-12)
        cos_ww = round(float(wvp @ wv), 4)
        flip_acc = round(1.0 - float(accs1[0]), 4)
        # D3 random-direction control
        rng = np.random.default_rng(SEED_RAND + L)
        rv = rng.standard_normal(X.shape[1])
        rv /= np.linalg.norm(rv)
        Xr = X - np.outer(X @ rv, rv)
        acc_rand = round(float(P111.ridge_dual_cv(
            Xr, [y] + y_perms, folds)[0]), 4)
        # D4 lambda sensitivity on Xp
        lam_scan = {}
        for lm in LAMS:
            a = P111.ridge_dual_cv(Xp, [y], folds, lam=lm)[0]
            lam_scan[str(lm)] = round(float(a), 4)
        # D5 residual null position (perm null of acc on Xp)
        null_accs = P111.ridge_dual_cv(Xp, y_perms, folds)
        mu_null = float(np.mean(null_accs))
        sd_null = float(np.std(null_accs)) + 1e-12
        z_resid = round((float(accs1[0]) - mu_null) / sd_null, 3)
        rep[str(L)] = dict(
            D0=d0, D1_fold_accs=fold_accs,
            D2=dict(cos_ww=cos_ww, flip_acc=flip_acc),
            D3_rand_acc=acc_rand,
            D4_lam=lam_scan,
            D5=dict(null_mu=round(mu_null, 4),
                    null_sd=round(sd_null, 4), z=z_resid),
            proj_resid_norm=res_norm)
        log(f'L{L}: {json.dumps(rep[str(L)])}')
        del X, Xp, Xr
    # verdict
    v = rep[str(LAYERS[0])]
    lam_rec = any(a >= 0.5 for L2 in LAYERS
                  for a in rep[str(L2)]['D4_lam'].values())
    rand_below = all(rep[str(L)]['D3_rand_acc'] < 0.45 for L in LAYERS)
    anti = all(rep[str(L)]['D2']['flip_acc'] >= 0.55 and
               rep[str(L)]['D2']['cos_ww'] < -0.3 for L in LAYERS)
    if lam_rec:
        verdict = 'BELOWCHANCE_LAMBDA_MISMATCH'
    elif rand_below:
        verdict = 'REMOVAL_PROCEDURE_ARTIFACT'
    elif anti:
        verdict = 'ANTI_ALIGNED_REFIT'
    else:
        verdict = 'GENUINE_NEGATIVE_RESIDUAL'
    out = dict(layers=rep, verdict=verdict,
               gates=dict(lam_recover=lam_rec, rand_below=rand_below,
                          anti_aligned=anti))
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    log('VERDICT: ' + verdict)


def run_selftest():
    rng = np.random.default_rng(3)
    # planted direction signal; removal then refit sanity
    n, d = 60, 40
    y = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    X = rng.standard_normal((n, d)) * 0.5
    X[:, 7] += y * 2.0
    w = P111.ridge_dual_w(X, y)
    wv = w / np.linalg.norm(w)
    Xp = X - np.outer(X @ wv, wv)
    assert float(np.linalg.norm(Xp @ wv)) < 1e-8, 'trap-C removal'
    folds = [np.arange(f, n, 5) for f in range(5)]
    a0 = P111.ridge_dual_cv(X, [y], folds)[0]
    a1 = P111.ridge_dual_cv(Xp, [y], folds)[0]
    assert a0 > 0.8, f'trap-A planted acc {a0}'
    assert a1 < a0, f'trap-A removal must reduce acc ({a0}->{a1})'
    print(f'trap-A/C planted+removal PASS (acc {a0:.2f}->{a1:.2f})')
    print('selftest OK')


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if arg == 'selftest':
        run_selftest()
    elif arg == 'main':
        main()
    else:
        print('usage: p4263_belowchance.py [selftest|main]')
