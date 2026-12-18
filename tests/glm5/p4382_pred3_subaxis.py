"""P4382: prediction-3 test — wrong-donor rewriting stratified by whether
the injected delta's dominant axis endpoint is deterministic (P4380 purity
>= 0.9). Zero GPU.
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

RES = os.path.join(HERE, 'result', 'p4382_pred3_subaxis')
P38 = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
P42 = os.path.join(HERE, 'result', 'p4342_margin_decomp')
P74 = os.path.join(HERE, 'result', 'p4374_wrongdonor_ctrl')
P80 = os.path.join(HERE, 'result', 'p4380_pure_endpoint')

G_GAP = 0.15


def log(msg):
    print(msg, flush=True)


def sha256_file(fp):
    with open(fp, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def parse_key(k):
    a, b = k.split('_')
    return (int(a[2:]), b)


def selftest():
    # trap-1: toy donor_kd stratified computation
    am = np.array([1, 1, 2, 0])
    dj = np.array([0, 0, 2, 1])  # donor classes kd[jmap]
    det = np.array([1, 0, 1, 0])  # 1=deterministic, 0=not
    dk = am == dj
    assert abs(dk[det == 1].mean() - 0.5) < 1e-12
    assert abs(dk[det == 0].mean() - 0.0) < 1e-12
    # trap-2: endpoint key consistency int/str
    purity = {'ax0_+': 1.0, 'ax2_-': 0.5}
    pure = {k for k, v in purity.items() if v >= 0.9}
    assert parse_key('ax0_+') in {parse_key(p) for p in pure}
    # trap-3: jmap alignment
    kd = np.array([2, 0, 1])
    jmap = np.array([1, 2, 0])
    assert (kd[jmap] == np.array([0, 1, 2])).all()
    log('SELFTEST PASS')


def run_model(model):
    os.makedirs(RES, exist_ok=True)
    prereg_sha = sha256_file(os.path.join(HERE, 'p4382_PREREG_v1.md'))
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    U_src, _ = P19.source_subspaces(model, last)
    raw40 = np.load(os.path.join(P40, f'raw_{model}.npz'))
    ks = raw40['ks'].astype(np.int64)
    kd = raw40['kd'].astype(np.int64)
    z74 = np.load(os.path.join(P74, f'raw_{model}.npz'))
    r80 = json.load(open(os.path.join(P80, f'report_{model}.json'),
                         encoding='utf-8'))
    pur = {parse_key(k): v for k, v in r80['gate']['purity'].items()}
    pure = {k for k, v in pur.items() if v >= 0.9}

    steps_tab = []
    grouped = {'fullD': {1: [], 0: []}, 'wrong': {1: [], 0: []},
               'samed': {1: [], 0: []}}
    for si in range(1, 5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        D = z['Hd'].astype(np.float64) - z['Hr'].astype(np.float64)
        base = np.load(os.path.join(P42, f'base_{model}_step{si}.npz'))['base']
        valid = np.argmax(base.astype(np.float64), axis=1) == ks
        row = {'step': si}
        for arm, jkey in (('fullD', None), ('wrong', 'wrong'),
                          ('samed', 'samed')):
            am = z74[f'{si}:{arm}_c1_am'].astype(np.int64)
            if jkey is None:
                src = np.arange(len(kd))
            else:
                src = z74[f'{jkey}'].astype(np.int64)
            d = D[src] @ U_src.T
            donor_cls = kd[src]
            det = np.zeros(len(d), dtype=int)
            for i in range(len(d)):
                j = int(np.abs(d[i]).argmax())
                sn = '+' if d[i, j] >= 0 else '-'
                det[i] = 1 if (j, sn) in pure else 0
            dk = (am == donor_cls) & valid
            own = (am == kd) & valid
            g1 = float(dk[valid & (det == 1)].mean()) \
                if (valid & (det == 1)).any() else float('nan')
            g0 = float(dk[valid & (det == 0)].mean()) \
                if (valid & (det == 0)).any() else float('nan')
            n1 = int((valid & (det == 1)).sum())
            n0 = int((valid & (det == 0)).sum())
            grouped[arm][1].append(dk[valid & (det == 1)])
            grouped[arm][0].append(dk[valid & (det == 0)])
            row[f'{arm}_dk_det'] = round(g1, 4)
            row[f'{arm}_dk_nondet'] = round(g0, 4)
            row[f'{arm}_n_det'] = n1
            row[f'{arm}_n_nondet'] = n0
            row[f'{arm}_own_det'] = round(float(own[valid & (det == 1)].mean())
                                          if n1 else float('nan'), 4)
        steps_tab.append(row)
        log(f'step {si}: ' + json.dumps(row))

    pooled = {}
    for arm in ('fullD', 'wrong', 'samed'):
        a1 = [a for a in grouped[arm][1] if a.size]
        a0 = [a for a in grouped[arm][0] if a.size]
        m1 = float(np.concatenate(a1).mean()) if a1 else float('nan')
        m0 = float(np.concatenate(a0).mean()) if a0 else float('nan')
        pooled[arm] = dict(dk_det=round(m1, 4) if a1 else None,
                           dk_nondet=round(m0, 4) if a0 else None,
                           gap=round(m1 - m0, 4) if (a1 and a0) else None,
                           n_det=int(sum(a.size for a in a1)),
                           n_nondet=int(sum(a.size for a in a0)))
    gap = pooled['wrong']['gap']
    if gap is None:
        verdict = 'PRED3_NOT_ESTIMABLE'
    else:
        verdict = 'PRED3_CONFIRMED' if gap >= G_GAP else 'PRED3_FAIL'

    report = dict(
        prereg_sha=prereg_sha, model=model, verdict=verdict,
        gate=dict(pooled=pooled, gap_threshold=G_GAP),
        steps_table=steps_tab,
    )
    with open(os.path.join(RES, f'report_{model}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict} wrong_gap={gap}')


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
