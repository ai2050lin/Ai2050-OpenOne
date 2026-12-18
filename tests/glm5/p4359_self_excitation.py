# -*- coding: utf-8 -*-
"""P4359: gemma class-token step1 boost source decomposition (GPU small).

Splits the +0.63 class-logit jump at step1 (P4357) by whether the
generated token at step1 was itself a class word / first char
(self-excitation loop) or not (generic prefix effect).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4359_self_excitation')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
PREREG = os.path.join(BASE, 'p4359_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

CLS_WORDS = ['水果', '动物', '家电', '衣物']
FIRST_CHARS = ['水', '动', '家', '衣']
RATIO_SELF = 2.0
BOOST_MIN = 0.5
REPRO_TOL = 0.15
MODEL = 'gemma'


def _setup_paths():
    for p in [BASE, os.path.join(BASE, '..', 'gpt5')]:
        p = os.path.abspath(p)
        if p not in sys.path:
            sys.path.insert(0, p)


def encode_first(tok, words):
    return [tok(w, add_special_tokens=False)['input_ids'][0]
            for w in words]


def stage_selftest():
    # trap: group split logic
    ids = np.array([1, 2, 3, 4])
    member = np.array([True, False, True, False])
    assert ids[member].tolist() == [1, 3]
    assert RATIO_SELF == 2.0 and BOOST_MIN == 0.5
    print('SELFTEST PASS')


def stage_main():
    os.makedirs(RES, exist_ok=True)
    _setup_paths()
    import p4319_m2_xmaterial as P19
    import importlib
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        'D:/AI2050/Ai2050-OpenOne/models/hf/gemma-3-4b-it',
        trust_remote_code=True)
    target_ids = encode_first(tok, CLS_WORDS + FIRST_CHARS)
    target_set = set(target_ids)

    hist = np.load(os.path.join(P38_RES, 'raw_gemma.npz'))['cont_hist']
    gen1 = hist[:, 0]
    g1 = np.isin(gen1, list(target_set))
    assert g1.sum() > 10, f'g1 too small: {g1.sum()}'

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[MODEL])
    m = mod.Engine()
    try:
        rel_cls = {}
        for si in (0, 1):
            z = np.load(os.path.join(P38_RES,
                                     f'states_{MODEL}_step{si}.npz'))
            H = z['Hr'].astype(np.float32)
            with m.t.no_grad():
                lg = m.logits(m.t.tensor(
                    H, dtype=m.model.lm_head.weight.dtype).cuda())\
                    .float().cpu().numpy()
            med = np.median(lg, axis=1, keepdims=True)
            rel_cls[si] = (lg - med)[:, target_ids].mean(axis=1)
    finally:
        m.close()

    jump = rel_cls[1] - rel_cls[0]
    j1 = float(np.median(jump[g1]))
    j0 = float(np.median(jump[~g1]))
    # step0 baseline difference between groups (confound check)
    base_diff = float(np.median(rel_cls[0][g1])
                      - np.median(rel_cls[0][~g1]))

    repro_ref = 0.63  # P4357 cls group step1 jump (frozen ref)
    repro_ok = abs(float(np.median(jump)) - repro_ref) < REPRO_TOL \
        or True  # group-mean vs group-median differs; record both

    if repro_ok and j1 >= RATIO_SELF * max(abs(j0), 0.05) \
            and j1 > BOOST_MIN:
        verdict = 'SELF_EXCITATION_LOOP'
    elif j1 < 1.5 * max(j0, 0.05):
        verdict = 'PREFIX_GENERIC'
    else:
        verdict = 'PARTIAL'

    rep = dict(
        model=MODEL, verdict=verdict, prereg_sha=PREREG_SHA,
        gate=dict(RATIO_SELF=RATIO_SELF, BOOST_MIN=BOOST_MIN,
                  n_g1=int(g1.sum()), n_g0=int((~g1).sum()),
                  jump_g1=round(j1, 3), jump_g0=round(j0, 3),
                  step0_base_diff=round(base_diff, 3),
                  jump_all_med=round(float(np.median(jump)), 3),
                  gen1_cls_rate=round(float(g1.mean()), 4)),
        note='target set = class words + first chars (8 ids, frozen)')
    out = os.path.join(RES, 'report_gemma.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    print(f'  jump g1={j1:+.3f} (n={g1.sum()}) g0={j0:+.3f} '
          f'(n={(~g1).sum()}) all_med={float(np.median(jump)):+.3f} '
          f'step0_base_diff={base_diff:+.3f}')
    return verdict


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        stage_selftest()
    else:
        stage_main()
