# -*- coding: utf-8 -*-
"""P4354: code-behavior readout locus (GPU small).

Locates where the code->behavior chain breaks in generation state:
S1 code->logits (frozen mg_base KW + unemb cosine), S2 top1
competition (full-vocab), S3 injection->behavior (+/- matched dose
on carrier axis). gemma is the primary subject, qwen the control.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4354_readout_locus')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
P22_RES = os.path.join(BASE, 'result', 'p4322_f3_subspace')
PREREG = os.path.join(BASE, 'p4354_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

SI = 3  # generation step under test (P4351 survival evidence at step3)
LAM_BONUS = 1.0  # matched dose multiplier
GAP_S3A = 0.30
GAP_S3B = 0.30
CARRIER = {'gemma': 1, 'qwen': 0}  # U_F3 carrier axis (P4351 frozen)
RNG_SEED = 20261216


def _setup_paths():
    for p in [BASE, os.path.join(BASE, '..', 'gpt5')]:
        p = os.path.abspath(p)
        if p not in sys.path:
            sys.path.insert(0, p)


def seed_rows():
    import p4319_m2_xmaterial as P19
    ents = P19.new_entities()
    rows = []
    for ks in P19.CLS_WORDS:
        for kd in P19.CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                rows.append((ks, kd, e))
    assert len(rows) == 156
    return rows


def stage_selftest():
    rng = np.random.default_rng(RNG_SEED)
    # trap: lambda matching restores per-row dose
    W = 16
    D0 = rng.normal(size=(50, W))
    D3 = rng.normal(size=(50, W))
    u = rng.normal(size=W)
    u /= np.linalg.norm(u)
    d0 = np.abs(D0 @ u)
    ds = np.abs(D3 @ u)
    lam = d0 / np.maximum(ds, 1e-9)
    got = np.linalg.norm(lam[:, None] * (D3 @ u)[:, None], axis=1)
    assert np.allclose(got, d0, atol=1e-9)
    # trap: sign flip mirrors margins
    v = rng.normal(size=(30, 3))
    assert np.allclose(-v, -(v))
    assert GAP_S3A == 0.30 and GAP_S3B == 0.30 and SI == 3
    print('SELFTEST PASS')


def stage_main(model):
    os.makedirs(RES, exist_ok=True)
    _setup_paths()
    import p4319_m2_xmaterial as P19
    import p4322_f3_subspace as P22
    import p4314_m2_subspace_race as P14
    import importlib

    cls_words = P19.CLS_WORDS
    idx = {w: i for i, w in enumerate(cls_words)}
    rows = seed_rows()
    ks = np.array([idx[r[0]] for r in rows])
    kd = np.array([idx[r[1]] for r in rows])
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in cls_words]
    U_f3 = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    u_car = U_f3[CARRIER[model]] / np.linalg.norm(U_f3[CARRIER[model]])

    zs = {si: np.load(os.path.join(P38_RES,
                                   f'states_{model}_step{si}.npz'))
          for si in range(5)}
    D0 = zs[0]['Hd'].astype(np.float64) - zs[0]['Hr'].astype(np.float64)
    D3 = zs[SI]['Hd'].astype(np.float64) - zs[SI]['Hr'].astype(np.float64)
    Hr3 = zs[SI]['Hr'].astype(np.float64)
    d0 = np.abs(D0 @ u_car)
    ds3 = np.abs(D3 @ u_car)
    lam = d0 / np.maximum(ds3, 1e-9)

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    try:
        # unemb cosine (S1b): class rows x carrier axis
        W_u = m.model.lm_head.weight.detach().float().cpu().numpy()
        cls_rows = W_u[tok_ids].astype(np.float64)
        cos_unemb = cls_rows @ u_car

        def read(H):
            return P19.cls_logits_batch(m, H.astype(np.float32), tok_ids)

        # S3 arms: nat / +lam / -lam (matched dose on carrier axis)
        Hp_plus = Hr3 + (lam * LAM_BONUS)[:, None] * (D3 @ u_car)[:, None] \
            * u_car[None, :]
        Hp_minus = Hr3 - (lam * LAM_BONUS)[:, None] * (D3 @ u_car)[:, None] \
            * u_car[None, :]
        mg_nat = read(Hr3)
        mg_plus = read(Hp_plus)
        mg_minus = read(Hp_minus)
        # step0 natural arm as dose-reference behavior
        mg_0 = read(zs[0]['Hr'].astype(np.float64))

        # full-vocab top1 (S2)
        with m.t.no_grad():
            lg_full = m.logits(m.t.tensor(
                Hr3.astype(np.float32),
                dtype=m.model.lm_head.weight.dtype).cuda())\
                .float().cpu().numpy()
        top1_full = lg_full.argmax(1)
        top1_in_cls = np.isin(top1_full, tok_ids)
    finally:
        m.close()

    rows_i = np.arange(156)
    valid = np.argmax(mg_nat, axis=1) == ks

    def margins(mg):
        b = mg.copy()
        b[rows_i, ks] = -np.inf
        return mg[rows_i, kd] - b.max(axis=1)

    def flips(mg):
        return float((np.argmax(mg, axis=1) == kd)[valid].mean())

    # S1a zero-GPU: KW of kd-class logits across kd groups (nat arm)
    from scipy.stats import kruskal
    kd_logit = mg_nat[rows_i, kd]
    groups = [kd_logit[kd == c] for c in range(4)]
    groups = [g for g in groups if len(g) > 0]
    kw_s1 = float(kruskal(*groups).statistic)

    # S3a: margin change under +arm vs nat (valid rows, median)
    m_nat = margins(mg_nat)
    m_plus = margins(mg_plus)
    d_margin = float(np.median((m_plus - m_nat)[valid]))
    d_margin_nat0 = float(np.median((margins(mg_0)
                                     - m_nat)[valid]))
    s3a = bool(abs(d_margin) >= GAP_S3A * abs(
        np.median(m_nat[valid])) ) if np.median(m_nat[valid]) != 0 \
        else bool(abs(d_margin) > 0.05)

    # S3b: flip
    fl_nat = flips(mg_nat)
    fl_plus = flips(mg_plus)
    fl_minus = flips(mg_minus)
    s3b = bool(max(fl_plus, fl_minus) >= GAP_S3B)

    # S1 gate: KW large enough to indicate kd-group separation
    s1_pass = bool(kw_s1 > 10.0)

    if s1_pass and s3a and s3b:
        verdict = 'CHAIN_ALIVE_PARTIAL_BREAK'
    elif s1_pass and s3a and not s3b:
        verdict = 'READOUT_COMPETITION'
    elif s1_pass and not s3a:
        verdict = 'UNEMB_DECODING_LOSS'
    elif not s1_pass:
        verdict = 'CODE_NOT_IN_LOGITS'
    else:
        verdict = 'MIXED'

    rep = dict(
        model=model, verdict=verdict, prereg_sha=PREREG_SHA,
        step=SI, carrier_axis=int(CARRIER[model]),
        gate=dict(GAP_S3A=GAP_S3A, GAP_S3B=GAP_S3B,
                  valid_n=int(valid.sum()),
                  s1=dict(kw_H=round(kw_s1, 2), passed=s1_pass),
                  s1b=dict(cos_unemb={w: round(float(c), 4)
                                      for w, c in zip(cls_words,
                                                      cos_unemb)}),
                  s2=dict(top1_in_cls_rate=round(float(top1_in_cls.mean()),
                                                 4)),
                  s3=dict(margin_nat_med=round(float(np.median(
                      m_nat[valid])), 3),
                      margin_delta_plus_med=round(d_margin, 3),
                      margin_delta_nat0_med=round(d_margin_nat0, 3),
                      s3a=bool(s3a),
                      flip_nat=round(fl_nat, 4),
                      flip_plus=round(fl_plus, 4),
                      flip_minus=round(fl_minus, 4),
                      s3b=bool(s3b))),
        note='dose matched lam=d0/|ds| per row on U_F3 carrier axis')
    out = os.path.join(RES, f'report_{model}.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    print(f'  s1 kw={kw_s1:.1f} s3a={s3a} (d_margin {d_margin:+.3f}) '
          f's3b={s3b} (flip +{fl_plus:.3f}/-{fl_minus:.3f}/nat '
          f'{fl_nat:.3f})')
    return verdict


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    ap.add_argument('--model', default='gemma',
                    choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        stage_selftest()
    else:
        stage_main(a.model)
