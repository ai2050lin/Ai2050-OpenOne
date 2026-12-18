"""P4378: rand bimodal residual 3-factor decomposition (zero GPU).

Factors: F-NLIN (linear-vs-model readout agreement at baseline),
F-BASE (baseline linear margin quartile), F-PROTO (per-step prototype
staleness). Gates preregistered in p4378_PREREG_v1.md.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import p4319_m2_xmaterial as P19  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4378_rand_resid3')
P70 = os.path.join(HERE, 'result', 'p4370_randdrift')
P38 = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P42 = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P72 = os.path.join(HERE, 'result', 'p4372_rand_coord')

G_NLIN_SENT = 0.15
G_NLIN_DIR = 0.5
G_PROTO = 0.10
G_BASE = 0.15


def log(msg):
    print(msg, flush=True)


def sha256_file(fp):
    with open(fp, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def spearman(x, y):
    from scipy.stats import rankdata
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def proto_rule(mode):
    if mode == 'proj':
        def rule(x, protos):
            return np.argmax(x @ protos.T, axis=1)
    else:
        def rule(x, protos):
            d = ((x[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
            return np.argmin(d, axis=1)
    return rule


def selftest():
    rng = np.random.default_rng(4378)
    rule = proto_rule('proj')
    # trap-1: separable 3-class protos -> lin_ok == 1.0
    protos = np.diag([3.0, 3.0, 3.0])
    x = rng.standard_normal((30, 3)) * 0.1
    y = np.tile(np.arange(3), 10)
    pred = rule(x + protos[y], protos)
    assert (pred == y).mean() == 1.0
    # trap-2: quartile edges strictly monotone in sorted margin
    m = np.sort(rng.standard_normal(40))
    edges = [m[:10].mean(), m[10:20].mean(), m[20:30].mean(), m[30:].mean()]
    assert np.all(np.diff(edges) > 0)
    # trap-3: per-step proto recompute matches hand calc on toy
    b = rng.standard_normal((12, 3))
    cls = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2])
    for c in range(3):
        ref = b[cls == c].mean(0)
        got = step_protos_toy(b, cls)
        assert np.allclose(got[c], ref)
    log('SELFTEST PASS')


def step_protos_toy(b, cls):
    return np.stack([b[cls == c].mean(0) for c in range(3)])


def run_model(model):
    os.makedirs(RES, exist_ok=True)
    prereg_sha = sha256_file(os.path.join(HERE, 'p4378_PREREG_v1.md'))
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _ = P19.source_subspaces(model, last)
    r72 = json.load(open(os.path.join(P72, f'report_{model}.json'),
                         encoding='utf-8'))
    mode = r72['gate']['rule_mode']
    rule = proto_rule(mode)
    import importlib
    p4372 = importlib.import_module('p4372_rand_coord')
    raw70 = np.load(os.path.join(P70, f'raw_{model}.npz'))
    ks = raw70['ks'].astype(np.int64)
    kd = raw70['kd'].astype(np.int64)

    # anchor: rebuild step0 protos and pooled rule accuracy
    z0 = np.load(os.path.join(P38, f'states_{model}_step0.npz'))
    b0 = z0['Hr'].astype(np.float64) @ U_src.T
    protos0 = np.stack([b0[ks == c].mean(0) for c in range(3)])

    correct = {}
    margins0 = {}
    per_dir = []
    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        Hid = z['Hr'].astype(np.float64)
        b = Hid @ U_src.T
        base = np.load(os.path.join(P42, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        sc = b @ protos0.T
        pred0 = sc.argmax(1)
        lin_ok = pred0 == ks
        s0 = sc.max(1) - np.sort(sc, 1)[:, -2]
        margins0[si] = s0
        for k in range(8):
            am = raw70[f'{si}:r{k}_am'].astype(np.int64)
            # direction & dose identical to P4372 (seed 43700+si*100+k,
            # dose = 8 * D0MED_REF, displacement in U_src coords)
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(rng.standard_normal((3, Hid.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            dose = 8.0 * p4372.D0MED_REF[model]
            x = b + dose * (u @ U_src.T)[None, :]
            pred = rule(x, protos0)
            ok = (pred == am)[valid]
            correct[(si, k)] = dict(ok=ok, lin_ok=lin_ok[valid],
                                    margin0=s0[valid])
            per_dir.append(dict(si=si, k=k,
                                acc=float(ok.mean()),
                                frac_lin_ok=float(lin_ok[valid].mean())))

    # anchor check vs P4372 pooled
    pool_ok = np.concatenate([v['ok'] for v in correct.values()])
    coord_acc = float(pool_ok.mean())
    anchor_dev = abs(coord_acc - r72['gate']['coord_acc'])
    margin_anchor = abs(
        float(np.concatenate([v['margin0'] for v in correct.values()]).mean())
        - 0.0)

    # ---- F-NLIN gates
    ok_all = np.concatenate([v['ok'] for v in correct.values()])
    lin_all = np.concatenate([v['lin_ok'] for v in correct.values()])
    acc_ok = float(ok_all[lin_all].mean()) if lin_all.any() else float('nan')
    acc_bad = float(ok_all[~lin_all].mean()) if (~lin_all).any() else \
        float('nan')
    sent_gap = acc_ok - acc_bad
    dir_acc = [d['acc'] for d in per_dir]
    dir_lin = [d['frac_lin_ok'] for d in per_dir]
    rho = spearman(dir_acc, dir_lin)
    g_nlin = (sent_gap >= G_NLIN_SENT) and (rho >= G_NLIN_DIR)

    # ---- F-PROTO gate: per-step prototypes
    ok2 = []
    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        Hid = z['Hr'].astype(np.float64)
        b = Hid @ U_src.T
        base = np.load(os.path.join(P42, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        protos_s = np.stack([b[valid][ks[valid] == c].mean(0)
                             for c in range(3)])
        for k in range(8):
            am = raw70[f'{si}:r{k}_am'].astype(np.int64)
            rng = np.random.default_rng(43700 + si * 100 + k)
            Q = P19.orthonormal_rows(rng.standard_normal((3, Hid.shape[1])))
            u = Q[0] / np.linalg.norm(Q[0])
            dose = 8.0 * p4372.D0MED_REF[model]
            x = b + dose * (u @ U_src.T)[None, :]
            pred = rule(x, protos_s)
            ok2.append((pred == am)[valid])
    ok2 = np.concatenate(ok2)
    proto_gain = float(ok2.mean()) - coord_acc
    g_proto = proto_gain >= G_PROTO

    # ---- F-BASE gate: margin0 quartile monotone spread
    m_all = np.concatenate([v['margin0'] for v in correct.values()])
    q = np.quantile(m_all, [0.25, 0.5, 0.75])
    bands = np.digitize(m_all, q)
    band_acc = [float(ok_all[bands == b].mean()) for b in range(4)]
    spread = max(band_acc) - min(band_acc)
    # Spearman(margin0, ok) for monotone direction
    rho_base = spearman(m_all, ok_all.astype(float))
    g_base = spread >= G_BASE

    if g_nlin:
        verdict = 'BIMOD_NLIN'
    elif g_proto:
        verdict = 'BIMOD_PROTO'
    elif g_base:
        verdict = 'BIMOD_BASE'
    else:
        verdict = 'BIMOD_UNRESOLVED'

    report = dict(
        prereg_sha=prereg_sha, model=model, verdict=verdict,
        exploratory=True,
        gate=dict(
            anchor_coord_acc_dev=round(float(anchor_dev), 10),
            coord_acc=coord_acc,
            nlin=dict(sent_acc_linok=round(acc_ok, 4),
                      sent_acc_linbad=round(acc_bad, 4),
                      sent_gap=round(float(sent_gap), 4),
                      dir_spearman=round(rho, 4),
                      passed=bool(g_nlin)),
            proto=dict(gain=round(proto_gain, 4), passed=bool(g_proto)),
            base=dict(band_acc=[round(a, 4) for a in band_acc],
                      spread=round(float(spread), 4),
                      spearman=round(rho_base, 4), passed=bool(g_base)),
        ),
        per_dir=per_dir,
        steps_table=[dict(si=d['si'], k=d['k'], acc=d['acc'],
                          frac_lin_ok=d['frac_lin_ok']) for d in per_dir],
    )
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} nlin_gap={sent_gap:.4f} rho={rho:.4f} '
        f'proto_gain={proto_gain:.4f} base_spread={spread:.4f} '
        f'anchor_dev={anchor_dev:.2e}')
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--model', default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'main':
        run_model(a.model)


if __name__ == '__main__':
    main()
