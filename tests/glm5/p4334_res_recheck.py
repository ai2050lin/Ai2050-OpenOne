# P4334 — gemma 残差离群复核（PREREG v1, 2026-12-16 20:10 冻结）
# 零 GPU：P4305/P4306 冻结 states，anova_layer 逐字口径，残差结构对比。
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4306_gelem_factorial as P06  # noqa: E402  (anova_layer/energies)
import p4305_qelem_factorial as P05  # noqa: E402  (BANDS for qwen)

RES = os.path.join(HERE, 'result', 'p4334_res_recheck')
P06_RES = os.path.join(HERE, 'result', 'p4306_gelem_factorial')
P05_RES = os.path.join(HERE, 'result', 'p4305_qelem_factorial')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4334_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


MODELS = {
    'gemma': dict(res=P06_RES, layers=34,
                  bands={n: r for n, r in P06.BANDS}),
    'qwen': dict(res=P05_RES, layers=40,
                 bands={n: r for n, r in P05.BANDS}),
}


def gini(x):
    x = np.sort(np.abs(x))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def selftest():
    rng = np.random.default_rng(7)
    H = rng.normal(size=(4, 3, 2, 2, 5))
    m, mains, ints, res = P06.anova_layer(H)
    rec = m.copy()
    N = int(np.prod(H.shape[:4]))
    for s in P06.SLOTS:
        sh = [1, 1, 1, 1, H.shape[4]]
        sh[P06.SLOT_AXES[s]] = mains[s].shape[0]
        rec = rec + mains[s].reshape(sh)
    for (s, t), I in ints.items():
        sh = [1, 1, 1, 1, I.shape[2]]
        sh[P06.SLOT_AXES[s]] = I.shape[0]
        sh[P06.SLOT_AXES[t]] = I.shape[1]
        rec = rec + I.reshape(sh)
    # constructive identity: H - rec == res exactly (orthogonal decompositn)
    assert np.abs((H - rec) - res).max() < 1e-10
    # additivity: mains/ints/res pairwise orthogonal under full-grid energy
    def flat_energy(X, ref_shape0):
        return float((X ** 2).sum()) * (N / ref_shape0)
    e_m = sum(flat_energy(mains[s], mains[s].shape[0]) for s in P06.SLOTS)
    e_i = sum(flat_energy(I, I.shape[0] * I.shape[1])
              for I in ints.values())
    e_r = float((res ** 2).sum())
    tot = float(((H - m) ** 2).sum())
    assert abs(e_m + e_i + e_r - tot) / tot < 1e-8
    assert PREREG_SHA
    log('selftest PASS (constructive identity + energy partition)')


def run_model(mdl):
    cfg = MODELS[mdl]
    z = np.load(os.path.join(cfg['res'],
                             f'states_{mdl}.npz'))['states']
    L = cfg['layers']
    assert z.shape[0] == L
    dims = (4, 13, 4, 4)
    H = z.reshape(L, *dims, -1)
    log(f'{mdl}: states {z.shape}')
    per_layer = {}
    for bname, rng_ in cfg['bands'].items():
        tot = e_m = e_i = e_r = 0.0
        for Lx in rng_:
            m, mains, ints, res = P06.anova_layer(H[Lx])
            t_, em_d, ei_d, er = P06.energies(m, mains, ints, res, H[Lx])
            tot += t_
            e_m += sum(em_d.values())
            e_i += sum(ei_d.values())
            e_r += er
        per_layer[bname] = dict(
            frac_main=round(e_m / tot, 4), frac_int=round(e_i / tot, 4),
            frac_res=round(e_r / tot, 4))
        log(f'  {bname}: {per_layer[bname]}')
    # residual structure at late band (concat residual over layers)
    late = list(cfg['bands']['late'])
    resf = np.concatenate([P06.anova_layer(H[Lx])[3].reshape(416, -1)
                           for Lx in late], 0)          # (nL*416, W)
    NCELL = 416
    # a) slot-conditional residual variance share
    slot_share = {}
    Hlate = np.concatenate([H[Lx].reshape(NCELL, -1) for Lx in late], 0)
    resl = resf
    slot_axes = {'q': 0, 'e': 1, 'c': 2, 'k': 3}
    dims = (4, 13, 4, 4)
    for s, ax in slot_axes.items():
        Rr = resl.reshape(len(late), *dims, -1)
        axes = tuple([0] + [i + 1 for i in range(4) if i != ax])
        means = Rr.mean(axis=axes)                    # (ds, W)
        scale = (len(late) * NCELL) / means.shape[0]
        e_between = float((means ** 2).sum()) * scale
        e_tot = float((Rr ** 2).sum())
        slot_share[s] = round(e_between / e_tot, 4)
    # b) residual spectrum + eff dim (cell x W over late layers)
    # subsample SVD for speed: cell-mean residual
    Rc = resl.reshape(len(late), NCELL, -1).mean(0)       # (416, W)
    s = np.linalg.svd(Rc, compute_uv=False)
    ev = s ** 2
    cum = np.cumsum(ev) / ev.sum()
    eff = int(np.searchsorted(cum, 0.9) + 1)
    # c) per-cell residual norm concentration
    cn = np.linalg.norm(resl.reshape(len(late), NCELL, -1), axis=2).mean(0)
    g = gini(cn)
    top1pct = float(np.sort(cn)[-4:].sum() / cn.sum())
    out = dict(model=mdl, prereg_sha=PREREG_SHA, per_layer=per_layer,
               slot_share=slot_share, resid_eff_dim=eff,
               cell_gini=round(g, 4),
               top1pct_share=round(top1pct, 4),
               sv_top10=[round(float(x / s[0]), 4) for x in s[:10]])
    log(f'  slot_share={slot_share} eff_dim={eff} gini={g:.3f} '
        f'top1%={top1pct:.3f}')
    json.dump(out, open(os.path.join(RES, f'report_{mdl}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


def verdict():
    rg = json.load(open(os.path.join(RES, 'report_gemma.json'),
                        encoding='utf-8'))
    rq = json.load(open(os.path.join(RES, 'report_qwen.json'),
                        encoding='utf-8'))
    conc = []
    conc.append(abs(rg['cell_gini'] - rq['cell_gini']) < 0.15)
    conc.append(rg['top1pct_share'] < 0.30 and rq['top1pct_share'] < 0.30)
    conc.append(rg['resid_eff_dim'] > 10)
    verdict = 'MODEL_PROPERTY' if all(conc) else \
        'CONCENTRATED_ARTIFACT_CANDIDATE'
    out = dict(verdict=verdict, concordant=conc,
               prereg_sha=PREREG_SHA)
    json.dump(out, open(os.path.join(RES, 'verdict.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT pooled = {verdict} concordant={conc}')


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if stage in ('selftest', 'all'):
        selftest()
    if stage in ('run', 'all'):
        run_model('gemma')
        run_model('qwen')
        verdict()
    print('SCRIPT_EXIT=0', flush=True)
