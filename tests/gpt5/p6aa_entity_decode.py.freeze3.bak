# -*- coding: utf-8 -*-
"""P6aa (3936): strict entity-span class decode (removes P6w's
class-token-in-span triviality). 16-way held-out NC cosine from entity
span states across P6w's nine layers, two folds by entity parity, ISO0
bare reference, r profile alongside (dual-metric). Prereg
P6AA_ENTITY_DECODE_STRICT_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6c_isa_expanded as p6c                                   # noqa: E402
import p6h_seed_replication as p6h                               # noqa: E402
import p6w_cat_recode as p6w                                     # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402

OUT = Path('tests/gpt5/result/p6aa_entity_decode')
LAYERS = p6w.LAYERS                              # (2,6,10,14,18,22,26,30,38)
N_PERM = 1000
ACC_GATE = 0.85
P_GATE = 0.05
REL_GATE = 0.05
SEED = 39361
BATCH = 12
VOCABS = (('A', p6c), ('B', p6h))


def folds_two(entities, labels):
    """Class-stratified parity split: within each label value, sorted
    entities alternate even/odd -> each class splits 2 train / 2 test
    (B-vocab unicode-sorted entities cluster classes otherwise)."""
    groups = {}
    for e, l in zip(entities, labels):
        groups.setdefault(l, []).append(e)
    ev = set()
    for l, es in groups.items():
        for i, e in enumerate(sorted(es)):
            if i % 2 == 0:
                ev.add((e, l))
    m_ev = np.array([(e, l) in ev for e, l in zip(entities, labels)], bool)
    return [(m_ev, ~m_ev), (~m_ev, m_ev)]


def nc_perm(X, y, folds, seed):
    """Two-fold NC decode acc mean + within-fold permutation p."""
    rng = np.random.default_rng(seed)
    accs, pools = [], []
    classes = np.array(sorted(set(y)))
    y = np.asarray(y)
    for tr, te in folds:
        acc = p6w.nc_decode(X, y, tr, classes)
        accs.append(acc)
        trX, ytr = X[tr], y[tr]
        present = [c for c in classes if (ytr == c).any()]
        cents = np.stack([trX[ytr == c].mean(0) for c in present])

        def nrm(a):
            return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True),
                                  1e-9)
        pred = np.array(present)[np.argmax(nrm(X[te]) @ nrm(cents).T, 1)]
        pools.append((pred.tolist(), y[te].tolist()))
    acc = float(np.mean(accs))
    hit = sum(a == b for p, yt in pools for a, b in zip(p, yt))
    ge = 0
    for _ in range(N_PERM):
        h2 = 0
        for p, yt in pools:
            perm = rng.permutation(len(yt))
            h2 += sum(a == b for a, b in
                      zip(p, [yt[i] for i in perm]))
        ge += h2 >= hit
    return acc, float((ge + 1) / (N_PERM + 1))


def true_material_aa(mod, model, smoke=False):
    """Smoke needs 2 entities/class (class-stratified folds split 1/1);
    p6x.true_material smoke uses 1/class -> empty folds."""
    rows, ents, l1_names, gmap = mod.build_rows(False)
    if smoke:
        keep = {e for e, _ in ents[::2]}      # 2 entities per class
        rows = [r for r in rows if r['ptype'] == 'TRUE_L1'
                and r['entity'] in keep][:32]
        ents = ents[::2]
    else:
        rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    spans = mod.spans_of(model, rows)
    return dict(rows=rows, spans=spans,
                prompts=[r['prompt'] for r in rows],
                labels=[r['l1'] for r in rows],
                iso=[e for e, _ in ents],
                ilabels=[li for _, li in ents])


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    res = {}
    try:
        for tag, mod in VOCABS if not smoke else VOCABS[:1]:
            mat = true_material_aa(mod, model, smoke)
            ents_list = list(mat['rows'][i]['entity']
                             for i in range(len(mat['rows'])))
            caps_full, _ = p6x.forward_cap(
                model, mat['prompts'], mat['spans'], mat['labels'],
                LAYERS, need_full=False)
            esp0 = [list(range(len(model.tok.encode(
                p, add_special_tokens=False)))) for p in mat['iso']]
            caps_iso, _ = p6x.forward_cap(model, mat['iso'], esp0,
                                          mat['ilabels'], LAYERS,
                                          need_full=False)
            y = list(mat['labels'])
            folds = folds_two(ents_list, y)
            dec_f, dec_i, p_f, r_f, r_i = {}, {}, {}, {}, {}
            for L in LAYERS:
                a, p = nc_perm(caps_full[(L, 'AM')], y, folds, SEED)
                dec_f[str(L)] = round(a, 4)
                p_f[str(L)] = round(p, 4)
                r_f[str(L)] = round(p6x.r_of(caps_full[(L, 'AM')],
                                             mat['labels']), 4)
                ai, pi = nc_perm(caps_iso[(L, 'AM')], mat['ilabels'],
                                 folds, SEED)
                dec_i[str(L)] = round(ai, 4)
                r_i[str(L)] = round(p6x.r_of(caps_iso[(L, 'AM')],
                                             mat['ilabels']), 4)
            a2 = dec_f[str(LAYERS[0])]
            v1 = ('CLASS-READOUT-PERSISTENT'
                  if min(dec_f.values()) >= ACC_GATE
                  and max(p_f.values()) < P_GATE else 'LOSS-LAYERED')
            dips = [L for L in LAYERS
                    if dec_f[str(L)] < dec_i[str(L)] - REL_GATE]
            v2 = ('CONTEXT-NONDESTRUCTIVE' if not dips
                  else 'CONTEXT-DIP:' + ','.join(map(str, dips)))
            res[tag] = dict(dec_full=dec_f, dec_iso=dec_i, p_full=p_f,
                            r_full=r_f, r_iso=r_i,
                            verdict_v1=v1, verdict_v2=v2)
            print(f'{tag} V1={v1} V2={v2}', flush=True)
    finally:
        model.close()
    body = dict(phase=3936, smoke=smoke, prereg=
                'research/glm5/docs/P6AA_ENTITY_DECODE_STRICT_PREREG_v1.md',
                seed=SEED, layers=list(LAYERS), cells=res,
                verdict={k: dict(v1=v['verdict_v1'], v2=v['verdict_v2'])
                         for k, v in res.items()})
    name = 'smoke_report.json' if smoke else 'report.json'
    (OUT / name).write_text(json.dumps(body, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    print(f'VERDICT: {body["verdict"]}', flush=True)
    return body


def selftest():
    assert LAYERS == (2, 6, 10, 14, 18, 22, 26, 30, 38)
    assert ACC_GATE == 0.85 and P_GATE == 0.05 and REL_GATE == 0.05
    assert SEED == 39361 and N_PERM == 1000
    rows, ents, l1n, gmap = p6c.build_rows(False)
    tr = [r for r in rows if r['ptype'] == 'TRUE_L1']
    assert len(tr) == 64
    ents_list = [r['entity'] for r in tr]
    assert len(set(ents_list)) == 64          # 1 row per entity
    y_true = [r['l1'] for r in tr]
    folds = folds_two(ents_list, y_true)
    assert folds[0][0].sum() == 32
    import collections as _cl
    for m_tr, m_te in folds:
        ctr = _cl.Counter(y_true[i] for i in range(64) if m_tr[i])
        cte = _cl.Counter(y_true[i] for i in range(64) if m_te[i])
        assert all(ctr[c] == 2 and cte[c] == 2 for c in range(16))
    rows_b2, ents_b2, l1n_b2, _ = p6h.build_rows(False)
    trb = [r for r in rows_b2 if r['ptype'] == 'TRUE_L1']
    yb = [r['l1'] for r in trb]
    for m_tr, m_te in folds_two([r['entity'] for r in trb], yb):
        ctr = _cl.Counter(yb[i] for i in range(len(yb)) if m_tr[i])
        cte = _cl.Counter(yb[i] for i in range(len(yb)) if m_te[i])
        assert all(ctr[c] == 2 and cte[c] == 2 for c in range(16))
    y = [0, 1] * 20
    rng = np.random.default_rng(5)
    X = np.stack([np.eye(8)[yy] * 3.0 + rng.standard_normal(8) * 0.1
                  for yy in y])
    f2 = folds_two([i // 2 for i in range(40)], y)
    acc, p = nc_perm(X, y, f2, 7)
    assert acc == 1.0 and p <= 0.01, (acc, p)
    X2 = rng.standard_normal((40, 8))
    acc2, p2 = nc_perm(X2, y, f2, 7)
    assert acc2 < 0.6 and p2 > 0.05
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
