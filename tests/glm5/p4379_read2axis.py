"""P4379: content-identity (fullD) -> axis displacement mapping (zero GPU).

Tests whether the P4374 content-identity rewriting is mediated by pair-axis
coordinate displacement: dominant-axis endpoint rule predicts observed am.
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

RES = os.path.join(HERE, 'result', 'p4379_read2axis')
P38 = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
P71 = os.path.join(HERE, 'result', 'p4371_dose_synth_decomp')
P74 = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')

G_PURITY = 0.8
G_MAP = 0.8
G_BASE = 0.15
G_OFF = 0.6


def log(msg):
    print(msg, flush=True)


def sha256_file(fp):
    with open(fp, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def selftest():
    # trap-1: endpoint mapping round-trip on toy
    am = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    sgn = np.array([1, 1, 1, -1, -1, 1, 1, 1, 1])
    got = {}
    for s in (1, -1):
        m = sgn == s
        h = np.bincount(am[m], minlength=3)
        got[s] = (int(h.argmax()), float(h.max() / m.sum()))
    assert got[1][0] == 2 and got[-1][0] == 1
    assert got[1][1] == 4 / 7 and got[-1][1] == 1.0
    # trap-2: dominant-axis rule picks correct (j, sign)
    d = np.array([0.1, -2.0, 0.5])
    j = int(np.abs(d).argmax())
    assert j == 1 and np.sign(d[j]) == -1
    # trap-3: jmap self-consistency (toy)
    jmap = np.array([3, 0, 1, 2])
    D = np.arange(12).reshape(4, 3)
    assert (D[jmap][0] == D[3]).all()


def run_model(model):
    os.makedirs(RES, exist_ok=True)
    prereg_sha = sha256_file(os.path.join(HERE, 'p4379_PREREG_v1.md'))
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _ = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    z71 = np.load(os.path.join(P71, f'raw_{model}.npz'))
    z74 = np.load(os.path.join(P74, f'raw_{model}.npz'))

    # ---- axis endpoint mapping from ax{j}_c4 stratified by sign(proj_j)
    mapping = {}
    purity = {}
    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        proj = D @ U_src.T
        for j in range(3):
            am = z71[f'{si}:ax{j}_c4_am'].astype(np.int64)
            for s in (1, -1):
                m = np.sign(proj[:, j]) == s
                if m.sum() < 5:
                    continue
                h = np.bincount(am[m], minlength=3)
                key = (j, s)
                mapping.setdefault(key, []).append(int(h.argmax()))
                purity.setdefault(key, []).append(
                    float(h.max() / m.sum()))
    endpoint = {}
    pur_rep = {}
    for key, votes in mapping.items():
        h = np.bincount(np.array(votes), minlength=3)
        endpoint[key] = int(h.argmax())
        pur_rep[f'ax{key[0]}_{"p" if key[1] > 0 else "m"}'] = dict(votes={int(c): int(n) for c, n in
                                        enumerate(h)},
                                 mean_step_purity=round(
                                     float(np.mean(purity[key])), 4))
    pur_vals = [p['mean_step_purity'] for p in pur_rep.values()]
    min_pur = min(pur_vals) if pur_vals else 0.0
    mapping_ok = min_pur >= G_PURITY and len(endpoint) == 6

    # ---- main test: predicted class from dominant axis displacement
    rows = []
    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        d0 = np.linalg.norm(D @ U_src.T, axis=1)
        ds = np.linalg.norm(D @ U_src.T, axis=1)
        lam = d0 / np.maximum(ds, 1e-12)
        base = np.load(os.path.join(
            P40.replace('p4340_src_dm', 'p4342_margin_decomp'),
            f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        for arm, jkey in (('fullD_c1_am', None),
                          ('wrong_c1_am', 'wrong'),
                          ('samed_c1_am', 'samed')):
            am = z74[f'{si}:{arm}'].astype(np.int64)
            if jkey is None:
                Dinj = D
            else:
                jmap = z74[f'jmap_{jkey}'].astype(np.int64) \
                    if f'jmap_{jkey}' in z74.files else None
                if jmap is None:
                    # rebuild from stored wrong/samed index arrays
                    jmap = z74[f'{jkey}'].astype(np.int64)
                Dinj = D[jmap]
            disp = lam[:, None] * (Dinj @ U_src.T)
            pred = np.empty(len(disp), dtype=np.int64)
            for i in range(len(disp)):
                j = int(np.abs(disp[i]).argmax())
                pred[i] = endpoint.get((j, int(np.sign(disp[i, j]))), -1)
            vv = valid & (pred >= 0)
            acc = float((pred[vv] == am[vv]).mean()) if vv.any() else \
                float('nan')
            h = np.bincount(am[vv], minlength=3)
            base_maj = float(h.max() / vv.sum()) if vv.any() else \
                float('nan')
            off_ratio = float(np.median(
                np.linalg.norm(disp, axis=1) /
                np.maximum(lam * np.linalg.norm(Dinj, axis=1), 1e-12)))
            rows.append(dict(si=si, arm=arm.split('_am')[0],
                             map_acc=round(acc, 4),
                             baseline_maj=round(base_maj, 4),
                             off_axis_ratio=round(off_ratio, 4),
                             n_valid=int(vv.sum())))

    def arm_rows(name):
        return [r for r in rows if r['arm'] == name]

    fd = arm_rows('fullD')
    map_acc = float(np.mean([r['map_acc'] for r in fd]))
    base_maj = float(np.mean([r['baseline_maj'] for r in fd]))
    off_med = float(np.median([r['off_axis_ratio'] for r in rows]))

    if not mapping_ok or off_med < 0.05:
        verdict = 'MAPPING_WEAK'
    elif map_acc >= G_MAP and map_acc >= base_maj + G_BASE:
        verdict = 'MEDIATED_BY_AXIS'
    elif map_acc < G_OFF:
        verdict = 'OFF_AXIS_CONTENT'
    else:
        verdict = 'PARTIAL_AXIS_MEDIATION'

    endpoint_json = {f'ax{k[0]}_{"p" if k[1] > 0 else "m"}': v
                     for k, v in endpoint.items()}
    report = dict(
        prereg_sha=prereg_sha, model=model, verdict=verdict,
        gate=dict(
            mapping=endpoint_json, mapping_purity=pur_rep,
            min_purity=round(min_pur, 4), mapping_ok=bool(mapping_ok),
            fullD_map_acc=round(map_acc, 4),
            fullD_baseline=round(base_maj, 4),
            off_axis_ratio_median=round(off_med, 4),
            per_arm=[dict(si=r['si'], arm=r['arm'], map_acc=r['map_acc'],
                          baseline=r['baseline_maj'],
                          off=r['off_axis_ratio'],
                          n=r['n_valid']) for r in rows],
        ),
        steps_table=[dict(si=r['si'], arm=r['arm'], map_acc=r['map_acc'],
                          baseline_maj=r['baseline_maj'],
                          off_axis_ratio=r['off_axis_ratio'],
                          n_valid=r['n_valid']) for r in rows],
    )
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} map_acc={map_acc:.4f} '
        f'baseline={base_maj:.4f} min_pur={min_pur:.4f} '
        f'off_ratio={off_med:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--model', default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
        log('SELFTEST PASS')
    elif a.stage == 'main':
        run_model(a.model)


if __name__ == '__main__':
    main()
