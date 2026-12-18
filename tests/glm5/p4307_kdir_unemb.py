# -*- coding: utf-8 -*-
"""P4307 - class-word slot main-effect direction vs unembedding row cos
(zero GPU; frozen vectors.npz from P4284/P4305/P4306).

PREREG v1 (frozen 2026-12-16 12:34, tests/glm5/p4307_PREREG_v1.md).
For each model: mains_k[L, w] (w in {水果,动物,家电}) per-layer cos vs
unembedding reference row (mean over the word's token rows; first-token
variant registered). Gate G-CLASSDIR: late-band median cos >= 0.3 ->
READOUT_ALIGNED else DIVERGED, must exceed rand-row q95 (seed 4307).
stages: selftest (CPU) / main (CPU).
"""
import argparse
import json
import os
import time

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RES = os.path.join(HERE, 'result', 'p4307_kdir_unemb')
os.makedirs(RES, exist_ok=True)
PREREG_SHA = ('f664242ab9a7c1caca93586d0b08d0f66ca95c0378d020a9b5eecd0729fe0fbc')
assert __import__('hashlib').sha256(open(
    os.path.join(HERE, 'p4307_PREREG_v1.md'), 'rb').read()).hexdigest() == PREREG_SHA

SEED = 4307
CLASSW = ['一种', '水果', '动物', '家电']
WORDS = CLASSW[1:]
GATE = 0.3
N_RAND = 100
MODELS = {
    'glm': dict(vectors=os.path.join(HERE, 'result',
                                    'p4284_element_factorial', 'vectors.npz'),
                folder=os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
                weight_key='lm_head.weight', late=range(30, 40)),
    'qwen': dict(vectors=os.path.join(HERE, 'result',
                                      'p4305_qelem_factorial', 'vectors.npz'),
                 folder=os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B'),
                 weight_key='lm_head.weight', late=range(30, 40)),
    'gemma': dict(vectors=os.path.join(HERE, 'result',
                                       'p4306_gelem_factorial', 'vectors.npz'),
                  folder=os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it'),
                  weight_key='language_model.model.embed_tokens.weight',
                  late=range(24, 34)),
}

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def find_shard(folder, key):
    """Return (shard_path, tensor_meta) containing key without full load."""
    import glob as _g
    idx = os.path.join(folder, 'model.safetensors.index.json')
    if os.path.exists(idx):
        m = json.load(open(idx, encoding='utf-8'))
        fn = m['weight_map'].get(key)
        if fn is None:
            raise KeyError(f'{key} not in index')
        return os.path.join(folder, fn)
    for fn in sorted(_g.glob(os.path.join(folder, '*.safetensors'))):
        with safe_open(fn, framework='pt') as f:
            if key in f.keys():
                return fn
    raise KeyError(f'{key} not found in {folder}')


def read_rows(folder, key, ids):
    """Read unembedding rows for token ids (f32 numpy, (len(ids), W))."""
    fn = find_shard(folder, key)
    with safe_open(fn, framework='pt') as f:
        ten = f.get_tensor(key)
        rows = ten[ids].float().numpy()
    return rows


def unit(x):
    n = np.linalg.norm(x)
    return x / (n + 1e-12)


def cos_layers(M, ref):
    """M: (L, W) rows; ref: (W,). Returns (L,) f64 cos."""
    Mf = M.astype(np.float64)
    rf = unit(ref.astype(np.float64))
    nn = np.linalg.norm(Mf, axis=1) + 1e-12
    return (Mf @ rf) / nn


def analyze_model(tag, cfg):
    tok = AutoTokenizer.from_pretrained(cfg['folder'], local_files_only=True)
    mains_k = np.load(cfg['vectors'])['mains_k']   # (L, 4, W)
    L, _, W = mains_k.shape
    out = dict(layers=int(L), width=int(W), words={})
    # rand reference rows
    rng = np.random.default_rng(SEED)
    vocab = tok.vocab_size
    rand_ids = [int(x) for x in rng.integers(256, vocab, N_RAND)]
    rand_rows = read_rows(cfg['folder'], cfg['weight_key'], rand_ids)
    rand_mean = rand_rows.mean(0)
    rand_late = cos_layers(mains_k[:, 0, :], rand_mean)[list(cfg['late'])]
    rand_q95 = float(np.quantile(rand_late, 0.95))
    out['rand_q95'] = rand_q95
    for wi, w in enumerate(WORDS, start=1):
        enc = tok.encode(w, add_special_tokens=False)
        rows = read_rows(cfg['folder'], cfg['weight_key'], enc)
        ref_mean = rows.mean(0)
        ref_first = rows[0]
        c_mean = cos_layers(mains_k[:, wi, :], ref_mean)
        c_first = cos_layers(mains_k[:, wi, :], ref_first)
        li = list(cfg['late'])
        med_mean = float(np.median(c_mean[li]))
        med_first = float(np.median(c_first[li]))
        aligned = bool(med_mean >= GATE and med_mean > rand_q95)
        out['words'][w] = dict(
            n_tok=len(enc),
            cos_mean=[float(x) for x in c_mean],
            cos_first=[float(x) for x in c_first],
            late_med_mean=med_mean, late_med_first=med_first,
            late_max_mean=float(np.max(c_mean[li])),
            g_classdir='READOUT_ALIGNED' if aligned else 'DIVERGED',
            over_rand=bool(med_mean > rand_q95))
        log(f'{tag} {w}: n_tok={len(enc)} late_med={med_mean:+.3f} '
            f'(first {med_first:+.3f}) max={out["words"][w]["late_max_mean"]:+.3f} '
            f'rand_q95={rand_q95:+.3f} -> {out["words"][w]["g_classdir"]}')
    aligned_n = sum(1 for w in out['words'].values()
                    if w['g_classdir'] == 'READOUT_ALIGNED')
    if aligned_n >= 2:
        joint = 'KDIR_CROSS_ALIGNED'
    elif aligned_n == 0:
        joint = 'KDIR_CROSS_DIVERGED'
    else:
        joint = 'KDIR_CROSS_MIXED'
    out['joint'] = joint
    out['aligned_n'] = aligned_n
    log(f'{tag} joint={joint} aligned={aligned_n}/3')
    return out


def main():
    t0 = time.time()
    report = {}
    for tag, cfg in MODELS.items():
        log(f'--- {tag}')
        report[tag] = analyze_model(tag, cfg)
    counts = [report[t]['aligned_n'] for t in MODELS]
    verdict = ('KDIR_3OF3_ALIGNED' if all(c == 3 for c in counts) else
               'KDIR_2OF3_ALIGNED' if sorted(counts)[-2] >= 2 else
               'KDIR_1OF3_ALIGNED' if max(counts) >= 1 else
               'KDIR_0OF3_ALIGNED')
    report['verdict'] = verdict
    report['meta'] = dict(phase='p4307', seed=SEED, gate=GATE,
                          prereg_sha=PREREG_SHA, elapsed=time.time() - t0)
    log(f'VERDICT: {verdict}')
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    return report


def selftest():
    rng = np.random.default_rng(1)
    # st1: aligned synthetic -> cos ~1, gate passes
    ref = rng.standard_normal(64)
    M = np.stack([10 * ref for _ in range(5)])
    c = cos_layers(M, ref)
    assert abs(float(np.median(c)) - 1.0) < 1e-6 and np.median(c) >= GATE
    # st2: orthogonal -> cos ~0, gate fails
    ref2 = rng.standard_normal(64)
    M2 = np.zeros((5, 64))
    r2u = unit(ref2)
    v = ref - (ref @ r2u) * r2u          # ref with its ref2 component removed
    M2[:] = 10 * unit(v)
    c2 = cos_layers(M2, ref2)
    assert abs(float(np.median(c2))) < 1e-6 and np.median(c2) < GATE
    log('st1/st2 cos gate branches OK')
    # st3: find_shard handles index json (glm)
    fn = find_shard(MODELS['glm']['folder'], 'lm_head.weight')
    assert os.path.exists(fn)
    rows = read_rows(MODELS['glm']['folder'], 'lm_head.weight', [0, 5])
    assert rows.shape[1] == 4096 and np.isfinite(rows).all()
    log('st3 shard read OK')
    # st4: rand arm reproducibility
    r1 = np.random.default_rng(SEED).integers(256, 100000, N_RAND)
    r2 = np.random.default_rng(SEED).integers(256, 100000, N_RAND)
    assert (r1 == r2).all()
    log('st4 rand arm seed stable OK')
    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main()
