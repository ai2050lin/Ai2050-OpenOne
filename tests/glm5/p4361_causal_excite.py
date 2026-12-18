# -*- coding: utf-8 -*-
"""P4361: self-excitation causal intervention (GPU small).

Same step0 seed states, three forced continuations (class word /
demonstrative / question particle) -> class-token logit response.
Randomizes the "generated token" across arms on identical states,
closing the causal gap left by P4359's observational grouping.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4361_causal_excite')
PREREG = os.path.join(BASE, 'p4361_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

ARMS = {'A_cls': '水果', 'B_dem': '这', 'C_q': '吗'}
CLS_WORDS = ['水果', '动物', '家电', '衣物']
GAP = 0.5
MODEL = 'gemma'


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
    # trap: arm texts differ
    assert len(set(ARMS.values())) == 3
    # trap: paired diff logic
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([0.5, 2.0, 2.0])
    d = a - b
    assert abs(float(np.median(d)) - 0.5) < 1e-9
    assert GAP == 0.5 and MODEL == 'gemma'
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
    cls_ids = [tok(w, add_special_tokens=False)['input_ids'][0]
               for w in CLS_WORDS]
    rows = seed_rows()
    seeds = [f'{e}算{ks}' for ks, kd, e in rows]

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[MODEL])
    m = mod.Engine()
    nl = P19.LAYERS_BY_MODEL[MODEL]
    try:
        arm_lg = {}
        for an, cont in ARMS.items():
            sents = [s + cont for s in seeds]
            H = P19.capture_last(m, sents, nl).astype(np.float32)
            with m.t.no_grad():
                lg = m.logits(m.t.tensor(
                    H, dtype=m.model.lm_head.weight.dtype).cuda())\
                    .float().cpu().numpy()
            med = np.median(lg, axis=1, keepdims=True)
            arm_lg[an] = (lg - med)[:, cls_ids].mean(axis=1)
    finally:
        m.close()

    from scipy.stats import wilcoxon
    dAB = arm_lg['A_cls'] - arm_lg['B_dem']
    dAC = arm_lg['A_cls'] - arm_lg['C_q']
    pAB = float(wilcoxon(dAB).pvalue)
    pAC = float(wilcoxon(dAC).pvalue)
    medAB = float(np.median(dAB))
    medAC = float(np.median(dAC))

    if medAB >= GAP and medAC >= GAP and pAB < 0.05 and pAC < 0.05:
        verdict = 'CAUSAL_SELF_EXCITATION'
    elif max(abs(medAB), abs(medAC)) < 0.2:
        verdict = 'STATE_NOT_TOKEN'
    else:
        verdict = 'PARTIAL_CAUSAL'

    # observational anchor: P4359 g1 jump +1.641 sign consistency
    rep = dict(
        model=MODEL, verdict=verdict, prereg_sha=PREREG_SHA,
        gate=dict(GAP=GAP,
                  arms={k: round(float(np.median(v)), 3)
                        for k, v in arm_lg.items()},
                  med_AB=round(medAB, 3), med_AC=round(medAC, 3),
                  p_AB=pAB, p_AC=pAC,
                  obs_ref_jump=1.641),
        note='paired per-row wilcoxon; relative logits '
             '(minus full-vocab median)')
    out = os.path.join(RES, 'report_gemma.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    print(f'  A={np.median(arm_lg["A_cls"]):+.3f} '
          f'B={np.median(arm_lg["B_dem"]):+.3f} '
          f'C={np.median(arm_lg["C_q"]):+.3f}; '
          f'A-B={medAB:+.3f}(p={pAB:.1e}) '
          f'A-C={medAC:+.3f}(p={pAC:.1e})')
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
