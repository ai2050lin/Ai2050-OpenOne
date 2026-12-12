# -*- coding: utf-8 -*-
"""P6ad (3939): common-mode vs class-specific decomposition of the huge
ISO0 L4 MLP delta (P6x finding), FULL arm as collapse control. Prereg
P6AD_COMMONMODE_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402

OUT = Path('tests/gpt5/result/p6ad_commonmode')
CM_BLOCKS = (2, 4, 6, 8)
N_PERM = 1000
SEED = 39391
CM_HI = 0.8
ETA_LO = 0.3
ETA_P = 0.05
COLLAPSE_RATIO = 5.0
VOCABS = (('A', p6cA), ('B', p6hB))


def true_material_aa(mod, model, smoke=False):
    rows, ents, l1_names, gmap = mod.build_rows(False)
    rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    if smoke:
        keep = {e for e, _ in ents[::2]}
        rows = [r for r in rows if r['entity'] in keep][:32]
        ents = ents[::2]
    spans = mod.spans_of(model, rows)
    return dict(rows=rows, spans=spans,
                prompts=[r['prompt'] for r in rows],
                labels=[r['l1'] for r in rows],
                iso=[e for e, _ in ents],
                ilabels=[li for _, li in ents])


def eta2_perm(D, labels, seed=SEED, n_perm=N_PERM):
    """Class eta-squared of rows of D with label-shuffle permutation."""
    y = np.asarray(labels)
    classes = sorted(set(y))
    total = ((D - D.mean(0, keepdims=True)) ** 2).sum()
    between = 0.0
    cents = {}
    for c in classes:
        rows = D[y == c]
        mu = rows.mean(0)
        cents[c] = mu
        between += len(rows) * ((mu - D.mean(0, keepdims=True)) ** 2).sum()
    eta = float(between / max(total, 1e-12))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        b2 = 0.0
        for c in classes:
            rows = D[yp == c]
            if len(rows) == 0:
                continue
            mu = rows.mean(0)
            b2 += len(rows) * ((mu - D.mean(0, keepdims=True)) ** 2).sum()
        ge += b2 >= between
    return eta, float((ge + 1) / (n_perm + 1)), cents


def decompose(D):
    m = D.mean(0)
    cm = float(np.linalg.norm(m) ** 2 /
               max(np.mean(np.linalg.norm(D, axis=1) ** 2), 1e-12))
    R = D - m
    s = np.linalg.svd(R, compute_uv=False)
    energy = s ** 2
    eff_rank = float(np.exp(-np.sum(
        (energy / max(energy.sum(), 1e-12)) *
        np.log(np.maximum(energy / max(energy.sum(), 1e-12), 1e-12)))))
    return dict(cm=cm, mean_norm=float(np.mean(np.linalg.norm(D, axis=1))),
                m_norm=float(np.linalg.norm(m)), eff_rank=eff_rank)


def verdict_v1(cm):
    if cm >= CM_HI:
        return 'COMMON-MODE-DOMINANT'
    if cm <= 0.3:
        return 'CLASS-STRUCTURED'
    return 'MIXED-MODE'


def verdict_v2(eta, p):
    if eta >= ETA_LO and p < ETA_P:
        return 'RESIDUAL-CLASS-ALIGNED'
    return 'RESIDUAL-CLASS-NULL'


def verdict_v3(cm_iso, eta_iso, cm_full, eta_full):
    if cm_iso >= COLLAPSE_RATIO * max(cm_full, 1e-6) and \
            eta_iso <= eta_full + 0.1:
        return 'COLLAPSE-COMMON-MODE'
    return 'COLLAPSE-REJECTED'


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    res = {}
    try:
        for tag, mod in VOCABS if not smoke else VOCABS[:1]:
            mat = true_material_aa(mod, model, smoke)
            iso_enc = [model.tok.encode(e, add_special_tokens=False)
                       for e in mat['iso']]
            caps_iso, _ = p6x.forward_cap(
                model, mat['iso'], [list(range(len(x))) for x in iso_enc],
                mat['ilabels'], CM_BLOCKS, need_full=True)
            caps_full, _ = p6x.forward_cap(
                model, mat['prompts'], mat['spans'], mat['labels'],
                CM_BLOCKS, need_full=True)
            cell = {}
            for b in CM_BLOCKS:
                D_iso = caps_iso[(b, 'MD')].astype(np.float64)
                D_full = caps_full[(b, 'MD')].astype(np.float64)
                assert np.linalg.norm(D_iso) > 0 and \
                    np.linalg.norm(D_full) > 0
                dec_i, dec_f = decompose(D_iso), decompose(D_full)
                e_i, p_i, _ = eta2_perm(D_iso, mat['ilabels'])
                e_f, p_f, _ = eta2_perm(D_full, mat['labels'])
                # cos of common-mode direction to class centroids (ISO)
                m = D_iso.mean(0)
                mn = m / max(np.linalg.norm(m), 1e-12)
                _, _, cents_i = eta2_perm(D_iso, mat['ilabels'])
                cos_mc = float(np.mean([
                    abs(float(mn @ (c / max(np.linalg.norm(c), 1e-12))))
                    for c in cents_i.values()]))
                cell[str(b)] = dict(
                    iso=dict(dec_i, eta2=round(e_i, 4), p=round(p_i, 4),
                             cos_m_cent=round(cos_mc, 4)),
                    full=dict(dec_f, eta2=round(e_f, 4), p=round(p_f, 4)))
                print(f"{tag} L{b} ISO cm={dec_i['cm']:.3f} "
                      f"norm={dec_i['mean_norm']:.1f} "
                      f"eta2={e_i:.3f}(p={p_i:.3f}) | "
                      f"FULL cm={dec_f['cm']:.3f} "
                      f"norm={dec_f['mean_norm']:.3f} "
                      f"eta2={e_f:.3f}", flush=True)
            b4 = cell['4']
            body = dict(
                phase=3939, smoke=smoke,
                verdict=dict(
                    V1=verdict_v1(b4['iso']['cm']),
                    V2=verdict_v2(b4['iso']['eta2'], b4['iso']['p']),
                    V3=verdict_v3(b4['iso']['cm'], b4['iso']['eta2'],
                                  b4['full']['cm'], b4['full']['eta2'])),
                prereg='research/glm5/docs/P6AD_COMMONMODE_PREREG_v1.md',
                blocks=cell)
            res[tag] = body
            print(f'{tag} verdict: {body["verdict"]}', flush=True)
    finally:
        model.close()
    out = res['A'] if smoke else res
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out


def selftest():
    rng = np.random.default_rng(3)
    # common-mode dominated matrix
    base = rng.standard_normal(4096) * 10
    D1 = np.stack([base + rng.standard_normal(4096) * 0.1
                   for _ in range(16)])
    d = decompose(D1.astype(np.float32))
    assert d['cm'] > 0.8, d['cm']
    assert verdict_v1(d['cm']) == 'COMMON-MODE-DOMINANT'
    # class-structured: 4 classes far apart, small noise
    D2 = np.concatenate([
        np.stack([np.eye(8)[c] * 5 + rng.standard_normal(8) * 0.5
                  for _ in range(4)]) for c in range(4)]).astype(np.float32)
    d2 = decompose(D2)
    assert d2['cm'] < 0.3, d2['cm']
    y2 = [c for c in range(4) for _ in range(4)]
    eta, p, _ = eta2_perm(D2, y2, seed=7, n_perm=100)
    assert eta > ETA_LO and p <= 0.05, (eta, p)
    assert verdict_v2(eta, p) == 'RESIDUAL-CLASS-ALIGNED'
    # null: random labels
    eta0, p0, _ = eta2_perm(rng.standard_normal((16, 8)).astype(np.float32),
                            list(range(8)) * 2, seed=11, n_perm=100)
    assert p0 > ETA_P, p0
    assert verdict_v3(0.9, 0.1, 0.05, 0.5) == 'COLLAPSE-COMMON-MODE'
    assert verdict_v3(0.1, 0.6, 0.05, 0.2) == 'COLLAPSE-REJECTED'
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
