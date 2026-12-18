"""P4380: pure uniform-dose axis endpoint mapping (GPU small) + rerun of
the P4379 mediation test with clean endpoints.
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

RES = os.path.join(HERE, 'result', 'p4380_pure_endpoint')
P38 = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
P42 = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P74 = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')

GAMMA_MAIN = 8.0
GAMMA_CHECK = 4.0
D0MED_REF = {'qwen': 733.93, 'gemma': 12283.86}
G_PURITY = 0.9
G_MAP = 0.8
G_BASE = 0.15
G_OFF = 0.6


def log(msg):
    print(msg, flush=True)


def sha256_file(fp):
    with open(fp, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def selftest():
    rng = np.random.default_rng(4380)
    # trap-1: uniform-dose injection row identity (broadcast)
    Hr = rng.standard_normal((6, 8))
    w = rng.standard_normal(8)
    w /= np.linalg.norm(w)
    dm = 3.0
    Hp = Hr + 1.0 * 8.0 * dm * w
    for i in range(6):
        assert np.abs(Hp[i] - (Hr[i] + 8.0 * dm * w)).max() < 1e-12
    # trap-2: dominant-axis rule round trip
    d = np.array([0.2, -1.5, 0.3])
    j = int(np.abs(d).argmax())
    assert j == 1 and np.sign(d[j]) == -1
    # trap-3: d0_med anchor (zero GPU)
    for mdl in ('qwen', 'gemma'):
        nl = P19.LAYERS_BY_MODEL[mdl]
        U_src, _ = P19.source_subspaces(mdl, nl - 1)
        z0 = np.load(os.path.join(P38, f'states_{mdl}_step0.npz'))
        D0 = z0['Hd'].astype(np.float64) - z0['Hr'].astype(np.float64)
        d0_med = float(np.median(np.linalg.norm(D0 @ U_src.T, axis=1)))
        ref = D0MED_REF[mdl]
        assert abs(d0_med - ref) / ref < 0.01, (mdl, d0_med)
    log('SELFTEST PASS')


def run_model(model):
    os.makedirs(RES, exist_ok=True)
    prereg_sha = sha256_file(os.path.join(HERE, 'p4380_PREREG_v1.md'))
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _ = P19.source_subspaces(model, last)
    M314 = importlib.import_module('p4314_m2_subspace_race')
    tok_ids = [M314.CLS_TOKEN1[model][w2] for w2 in P19.CLS_WORDS]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()

    raw40 = np.load(os.path.join(P40, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    z74 = np.load(os.path.join(P74, f'raw_{model}.npz'))
    raw_store = {}
    endpoint = {}
    purity = {}

    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        base = np.load(os.path.join(P42, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        for j in range(3):
            w = U_src[j]
            for sname, sign in (('+', 1.0), ('-', -1.0)):
                for g, gtag in ((GAMMA_MAIN, 'g8'), (GAMMA_CHECK, 'g4')):
                    Hp = Hr + sign * g * D0MED_REF[model] * w
                    lg = P19.cls_logits_batch(m, Hp.astype(np.float32),
                                              tok_ids)
                    am = np.argmax(lg, axis=1)
                    raw_store[f'{si}:ax{j}{sname}_{gtag}_am'] = am
                    if gtag == 'g8':
                        h = np.bincount(am[valid], minlength=3)
                        key = (j, sname)
                        endpoint.setdefault(key, []).append(int(h.argmax()))
                        purity.setdefault(key, []).append(
                            float(h.max() / valid.sum()))
                        raw_store[f'{si}:ax{j}{sname}_{gtag}_hist'] = h
        log(f'step {si} captured')
    m.close()

    ep = {k: int(np.bincount(np.array(v), minlength=3).argmax())
          for k, v in endpoint.items()}
    pur = {k: float(np.mean(v)) for k, v in purity.items()}
    min_pur = min(pur.values())
    mapping_ok = min_pur >= G_PURITY and len(ep) == 6

    # ---- mediation rerun with pure mapping
    rows = []
    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        base = np.load(os.path.join(P42, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        for arm, jkey in (('fullD', None), ('wrong', 'wrong'),
                          ('samed', 'samed')):
            am = z74[f'{si}:{arm}_c1_am'].astype(np.int64)
            Dinj = D if jkey is None else D[z74[f'{jkey}'].astype(np.int64)]
            d = Dinj @ U_src.T
            pred = np.full(len(d), -1, dtype=np.int64)
            for i in range(len(d)):
                j = int(np.abs(d[i]).argmax())
                sname = '+' if d[i, j] >= 0 else '-'
                pred[i] = ep.get((j, sname), -1)
            vv = valid & (pred >= 0)
            acc = float((pred[vv] == am[vv]).mean()) if vv.any() else \
                float('nan')
            h = np.bincount(am[vv], minlength=3)
            bm = float(h.max() / vv.sum()) if vv.any() else float('nan')
            rows.append(dict(si=si, arm=arm, map_acc=round(acc, 4),
                             baseline_maj=round(bm, 4), n=int(vv.sum())))

    fd = [r for r in rows if r['arm'] == 'fullD']
    map_acc = float(np.mean([r['map_acc'] for r in fd]))
    base_maj = float(np.mean([r['baseline_maj'] for r in fd]))

    if not mapping_ok:
        verdict = 'MAPPING_WEAK'
    elif map_acc >= G_MAP and map_acc >= base_maj + G_BASE:
        verdict = 'MEDIATED_BY_AXIS'
    elif map_acc < G_OFF:
        verdict = 'OFF_AXIS_CONTENT'
    else:
        verdict = 'PARTIAL_AXIS_MEDIATION'

    report = dict(
        prereg_sha=prereg_sha, model=model, verdict=verdict,
        gate=dict(
            endpoint={'ax%d_%s' % (k[0], k[1]): v for k, v in ep.items()},
            purity={'ax%d_%s' % (k[0], k[1]): round(v, 4)
                    for k, v in pur.items()},
            min_purity=round(min_pur, 4), mapping_ok=bool(mapping_ok),
            fullD_map_acc=round(map_acc, 4),
            fullD_baseline=round(base_maj, 4),
        ),
        steps_table=[dict(si=r['si'], arm=r['arm'], map_acc=r['map_acc'],
                          baseline_maj=r['baseline_maj'], n=r['n'])
                     for r in rows],
    )
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        **{k: np.asarray(v) for k, v in raw_store.items()})
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} map_acc={map_acc:.4f} '
        f'baseline={base_maj:.4f} min_pur={min_pur:.4f}')


import importlib  # noqa: E402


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
