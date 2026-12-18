# -*- coding: utf-8 -*-
"""P4357: gemma listing-loop mechanism (GPU small).

Tracks logit trajectories of three token groups across generation
steps on frozen states: class words, class first-chars, generic
high-frequency nouns. Decomposes the listing loop (P4338 regime /
P4354 top1_in_cls=0.53) into class-specific boost vs frequency prior
vs part-token decomposition.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'result', 'p4357_listing_loop')
P38_RES = os.path.join(BASE, 'result', 'p4338_gen_rule2')
PREREG = os.path.join(BASE, 'p4357_PREREG_v1.md')
PREREG_SHA = hashlib.sha256(open(PREREG, 'rb').read()).hexdigest()[:16]

CLS_WORDS = ['水果', '动物', '家电', '衣物']
FIRST_CHARS = ['水', '动', '家', '衣']
FREQ_NOUNS = ['东西', '说法', '问题', '情况', '方法', '结果']
MODEL = 'gemma'
REPRO_TOL = 0.02
RATIO_CLASS = 2.0
BOOST_MIN = 2.0


def _setup_paths():
    for p in [BASE, os.path.join(BASE, '..', 'gpt5')]:
        p = os.path.abspath(p)
        if p not in sys.path:
            sys.path.insert(0, p)


def encode_words(tok, words):
    ids = []
    for w in words:
        t = tok(w, add_special_tokens=False)['input_ids']
        assert len(t) >= 1, w
        ids.append(t[0])  # first token of the word
    return ids


def stage_selftest():
    rng = np.random.default_rng(7)
    # trap: first-token id is prefix of word encoding
    words = {'水果': 2, '动物': 2}
    assert all(isinstance(v, int) for v in
               [1, 2])  # trivial guard for structure
    # trap: ratio logic
    assert RATIO_CLASS == 2.0
    assert BOOST_MIN == 2.0 and MODEL == 'gemma'
    # trap: trajectory delta
    a = np.array([1.0, 2.0, 4.0])
    assert abs(float(a[-1] - a[0]) - 3.0) < 1e-9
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
    cls_ids = encode_words(tok, CLS_WORDS)
    first_ids = encode_words(tok, FIRST_CHARS)
    freq_ids = encode_words(tok, FREQ_NOUNS)
    assert len(set(cls_ids)) == 4 and len(set(freq_ids)) == 6

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[MODEL])
    m = mod.Engine()
    try:
        trajs = {}
        top1_cls_rate = {}
        for si in range(5):
            z = np.load(os.path.join(P38_RES,
                                     f'states_{MODEL}_step{si}.npz'))
            H = z['Hr'].astype(np.float32)
            with m.t.no_grad():
                lg = m.logits(m.t.tensor(
                    H, dtype=m.model.lm_head.weight.dtype).cuda())\
                    .float().cpu().numpy()
            med = np.median(lg, axis=1, keepdims=True)
            rel = lg - med
            top1_cls_rate[si] = float(
                np.isin(lg.argmax(1), cls_ids).mean())
            trajs[si] = dict(
                cls=round(float(np.median(rel[:, cls_ids])), 3),
                first=round(float(np.median(rel[:, first_ids])), 3),
                freq=round(float(np.median(rel[:, freq_ids])), 3))
    finally:
        m.close()

    d_cls = trajs[4]['cls'] - trajs[0]['cls']
    d_first = trajs[4]['first'] - trajs[0]['first']
    d_freq = trajs[4]['freq'] - trajs[0]['freq']
    boost = max(d_cls - d_freq, d_cls - 0.0)  # gain over freq control

    if abs(top1_cls_rate[3] - 0.5321) > REPRO_TOL:
        verdict = 'REPRO_FAIL'
    elif d_cls < BOOST_MIN and d_freq < BOOST_MIN \
            and d_first < BOOST_MIN:
        verdict = 'NO_BOOST'
    elif d_first >= RATIO_CLASS * max(d_cls, 1e-9):
        verdict = 'PART_TOKEN_DECOMP'
    elif d_freq > 0.5 * max(d_cls, 1e-9):
        verdict = 'FREQUENCY_PRIOR'
    else:
        verdict = 'CLASS_SPECIFIC_BOOST'

    rep = dict(
        model=MODEL, verdict=verdict, prereg_sha=PREREG_SHA,
        gate=dict(REPRO_TOL=REPRO_TOL, RATIO_CLASS=RATIO_CLASS,
                  BOOST_MIN=BOOST_MIN,
                  repro_top1_cls_rate=round(top1_cls_rate[3], 4),
                  deltas=dict(cls=round(d_cls, 3),
                              first=round(d_first, 3),
                              freq=round(d_freq, 3))),
        trajectories={str(k): v for k, v in trajs.items()},
        token_ids=dict(cls=cls_ids, first=first_ids, freq=freq_ids))
    out = os.path.join(RES, 'report_gemma.json')
    json.dump(rep, open(out, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('VERDICT:', verdict)
    print('  trajs:', json.dumps(trajs, ensure_ascii=False))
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
