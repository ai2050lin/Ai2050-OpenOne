# -*- coding: utf-8 -*-
"""P4410 - gemma hierarchy-spectrum collection: P4246 gemma edition.

Thin adapter over the validated p4246_hier_strip.py pipeline:
- engine swapped to kv_bf_gemma3 (streaming shard loader, gemma-3-4b-it)
- LAYERS monkey-patched 40 -> 34 (gemma-3-4b depth)
- G-A0 (dual-capture bit-identity) as the only instrument anchor;
  P4246 G-A1 (vs P4245 frozen npz) NOT applicable for gemma — no prior
  gemma P4245 run exists (honestly registered in PREREG v1).
- verdict layer = L33 (last layer, same P4246 convention), offline CPU.
Closes P4306 AXIS_NA (gemma spectrum-axis alignment untested).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4246_hier_strip as P46   # noqa: E402
import p4245_hierarchy_compress as P45   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4410_hier_strip_gemma')
os.makedirs(RES, exist_ok=True)
PREREG_SHA = None  # filled in main (import-time read kept out of selftest)
GEMMA_LAYERS = 34
SEED = 4410
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    """CPU checks: material identity + engine interface presence."""
    rows = P46.build_rows()
    assert len(rows) == 428 + 208, len(rows)
    kinds = [r[0] for r in rows]
    names = ['leaf', 'dom', 'super', 'base', 'ctrl', 'anch1', 'anch2']
    for kd in names:
        n_k = sum(1 for x in kinds if x == kd)
        assert n_k > 0, kd
    assert kinds.count('anch1') == kinds.count('anch2') == 104
    # P45 hierarchy structure consumed by verdict
    assert len(P45.HIER) == 5
    # engine interface subset: instance attrs in __init__, methods on class
    import kv_bf_gemma3 as G3
    import inspect
    src = inspect.getsource(G3.Engine.__init__)
    for a in ('self.t', 'self.tok', 'self.decoder'):
        assert a.split('.')[1] in src, a
    for meth in ('rope', 'qkv', 'attention', 'mlp_hidden', 'block', 'load',
                 'close'):
        assert hasattr(G3.Engine, meth), meth
    # config sanity from disk
    import json as _j
    c = _j.load(open(os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it',
                                  'config.json'), encoding='utf-8'))
    tl = c.get('num_hidden_layers') or c.get('text_config',
                                             {}).get('num_hidden_layers')
    assert tl == GEMMA_LAYERS, tl
    # verdict is engine-free: LAYERS monkey-patch does not affect verdict()
    assert P46.LAYERS == 40  # untouched at import
    log('selftest PASS')


def main():
    import hashlib
    sha = hashlib.sha256(open(os.path.join(
        HERE, 'p4410_hier_strip_gemma_PREREG_v1.md'), 'rb').read()).hexdigest()
    # instrument: engine + patched depth
    import kv_bf_gemma3
    P46.LAYERS = GEMMA_LAYERS
    P46.SEED = SEED  # permutation seeds derived from SEED inside verdict
    P46.RES = RES    # run_model saves states/meta here
    m = kv_bf_gemma3.Engine()
    rows = P46.build_rows()
    assert len(rows) == 428 + 208
    P46.material_check(m.tok, rows)
    log(f'material OK ({len(rows)} rows)')
    dev = P46.ga0(m, rows)
    log(f'G-A0 dev={dev}')
    assert dev == 0.0
    states = P46.capture(m, rows, 'gemma')
    np.savez_compressed(os.path.join(RES, 'states_gemma.npz'),
                        states=states)
    kinds = [r[0] for r in rows]
    names = ['leaf', 'dom', 'super', 'base', 'ctrl', 'anch1', 'anch2']
    keys = []
    for kd in names:
        ks = []
        for kd2, k, _s in rows:
            if kd2 == kd:
                ks.append(list(k) if isinstance(k, tuple) else k)
        keys.append(ks)
    meta = dict(kinds=kinds, keys=keys, ga0_dev=float(dev), n_rows=len(rows),
                model='gemma-3-4b-it', layers=GEMMA_LAYERS,
                prereg_sha=sha, engine='kv_bf_gemma3')
    with open(os.path.join(RES, 'meta_gemma.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    log(f'npz saved {states.shape}')
    del m, states
    import torch as _t
    _t.cuda.empty_cache()

    # ---- offline verdict (CPU), last layer ----
    layer = GEMMA_LAYERS - 1
    b = P46.load_bundle(RES, 'gemma', layer)
    rep = P46.verdict('gemma', b, layer=layer)
    rep['frozen'] = dict(seed=SEED, layers=GEMMA_LAYERS, layer=layer,
                         prereg_sha=sha, ga0_dev=0.0,
                         ga1='NOT_APPLICABLE_NO_PRIOR_GEMMA_RUN')
    rep['wall_min'] = round((time.time() - T0) / 60, 1)
    with open(os.path.join(RES, 'report_gemma.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    log(f'VERDICT = {rep["verdict"]} wall={rep["wall_min"]}min')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main()
