"""P4079 entity lexical logit-lens recheck via the REAL GLM readout path
(final RMSNorm -> lm_head), zero GPU.

P4070 (differential) + P4075 (raw-state projection) found no entity
lexical trace. P4052 showed GLM readout involves a norm conversion that
changes correlations. This phase redoes the P4075 measurement after the
true final RMSNorm conversion, closing the linear-readout corner of the
entity-information trichotomy.

Stages: selftest | main
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4079_llens'
SEED = 4079
# P4075 frozen anchors (raw-projection 口径, L34)
A_Z_ISA = -0.37
A_Z_BASE = -0.31


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_norm_w():
    """Final RMSNorm weight + eps from the glm4-9b-chat-hf checkpoint."""
    f = ROOT / 'models/hf/glm4-9b-chat-hf/model-00004-of-00004.safetensors'
    from safetensors import safe_open
    with safe_open(str(f), framework='pt') as sf:
        w = sf.get_tensor('model.norm.weight').float().numpy()
    cfg = json.loads((f.parent / 'config.json').read_text(
        encoding='utf-8'))
    eps = float(cfg['rms_norm_eps'])
    return w, eps


def rmsnorm(h, w, eps):
    """h: (...,H); out = h/rms(h) * w  (rms over last axis)."""
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap1: rmsnorm numeric example (rms = sqrt(mean(h^2)) = sqrt(12.5))
    out = rmsnorm(np.array([[3.0, 4.0]]), np.array([1.0, 2.0]), 0.0)
    exp = np.array([[3.0 / np.sqrt(12.5), 8.0 / np.sqrt(12.5)]])
    assert np.allclose(out, exp), f'trap1 rmsnorm {out} vs {exp}'
    log('trap1 rmsnorm numeric PASS')
    # trap2/3: synthetic recovery through P75.state_z in both 口径
    import p4070_entitycirc as P70
    import p4075_lexstate as P75
    W32 = P70.load_lmhead()
    H = W32.shape[1]
    w, eps = load_norm_w()
    es = [f'ent{i}' for i in range(8)]
    W = W32.copy()
    Wsets, dirs = [], []
    for i, e in enumerate(es):
        tid = 1000 + i * 10
        d = rng.standard_normal(H)
        d /= np.linalg.norm(d)
        dirs.append(d)
        # raw 口径: word row = d ; norm-lens 口径: state s with
        # rmsnorm(s) ∝ d  => s = d * (rms(w) scale irrelevant after
        # row-norm) * 1/w coordinatewise, so rmsnorm(s) ∝ d.
        s = (d / np.maximum(w, 1e-6))
        W[tid] = d
        W[tid + 1] = (d + 0.05 * rng.standard_normal(H))
        W[tid + 1] /= np.linalg.norm(W[tid + 1])
        W[tid + 2] = (d + 0.05 * rng.standard_normal(H))
        W[tid + 2] /= np.linalg.norm(W[tid + 2])
        Wsets.append(np.asarray([tid, tid + 1, tid + 2], dtype=int))
    D_raw = np.stack(dirs)
    zs_raw = P75.state_z(D_raw, W, Wsets, rng)
    assert min(zs_raw) > 2.0, f'trap2 raw recovery z={zs_raw}'
    log(f'trap2 raw-projection synthetic recovery PASS (min z={min(zs_raw):.1f})')
    # norm-lens: planted states s_i = 3*d_i/w (+tiny noise) so that
    # rmsnorm(s_i) ∝ d_i exactly (conversion must not swallow signal)
    S = np.stack([3.0 * (dirs[i] / w)
                  + 0.001 * rng.standard_normal(H)
                  for i in range(len(es))])
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    D_ll = rmsnorm(S, w, eps)
    D_ll = D_ll / np.linalg.norm(D_ll, axis=1, keepdims=True)
    zs_ll = P75.state_z(D_ll, W, Wsets, rng)
    assert min(zs_ll) > 2.0, f'trap3 norm-lens recovery z={zs_ll}'
    log(f'trap3 norm-lens synthetic recovery PASS (min z={min(zs_ll):.1f})')
    log('selftest ALL PASS')


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    import p4070_entitycirc as P70
    import p4075_lexstate as P75
    m, idx, e2c, es, classes, ce = P70.load_data()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    W32 = P70.load_lmhead()
    wids = P70.entity_vocab(tok, es)
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')
    w, eps = load_norm_w()

    # trap-A: P4075 raw-projection anchor at L34
    h = np.asarray(st24[P75.MAIN_L], dtype=np.float64)
    isa = np.stack([h[idx[f'Q0ISA|{e}']] for e in es])
    base = np.stack([h[idx[f'Q0BASE|{e}']] for e in es])
    isa = isa / np.linalg.norm(isa, axis=1, keepdims=True)
    base = base / np.linalg.norm(base, axis=1, keepdims=True)
    rng = np.random.default_rng(SEED)
    z_isa_raw = P75.state_z(isa, W32, Wsets, rng)
    rng = np.random.default_rng(SEED)
    z_base_raw = P75.state_z(base, W32, Wsets, rng)
    zi, zb = float(np.median(z_isa_raw)), float(np.median(z_base_raw))
    assert abs(zi - A_Z_ISA) < 0.05 and abs(zb - A_Z_BASE) < 0.05, \
        f'trap-A raw anchor z_isa={zi} z_base={zb}'
    log(f'trap-A P4075 raw anchor PASS (z_isa={zi:.3f} z_base={zb:.3f})')

    # main: norm-lens 口径, L20-38
    band = {}
    for L in range(20, 39):
        h = np.asarray(st24[L], dtype=np.float64)
        isa = np.stack([h[idx[f'Q0ISA|{e}']] for e in es])
        base = np.stack([h[idx[f'Q0BASE|{e}']] for e in es])
        isa = rmsnorm(isa, w, eps)
        base = rmsnorm(base, w, eps)
        isa = isa / np.linalg.norm(isa, axis=1, keepdims=True)
        base = base / np.linalg.norm(base, axis=1, keepdims=True)
        rng = np.random.default_rng(SEED + L)
        z_isa = P75.state_z(isa, W32, Wsets, rng)
        rng = np.random.default_rng(SEED + L)
        z_base = P75.state_z(base, W32, Wsets, rng)
        zi = float(np.median(z_isa))
        zb = float(np.median(z_base))
        dz = float(np.median(np.array(z_isa) - np.array(z_base)))
        band[L] = dict(z_isa=zi, z_base=zb, delta=dz,
                       z_isa_max=float(np.max(z_isa)))
        log(f'L{L}: z_isa med={zi:.2f} (max {band[L]["z_isa_max"]:.2f}) '
            f'z_base med={zb:.2f} delta={dz:.2f}')

    r34 = band[P75.MAIN_L]
    g1 = any(band[L]['z_isa_max'] >= 2.0 for L in band)
    g1_med = any(band[L]['z_isa'] >= 2.0 for L in band)
    g2 = any(abs(band[L]['delta']) >= 1.0 for L in band)
    if g1 or g1_med:
        verdict = 'LL_READABLE_FOUND'
    elif g2:
        verdict = 'LL_DELTA_FOUND'
    else:
        verdict = 'LL_NOT_READABLE_CONFIRMED'
    res = {'meta': {'phase': 4079, 'layer_main': P75.MAIN_L,
                    'n_entities': len(es), 'eps': eps,
                    'trap_A_raw': {'z_isa': zi, 'z_base': zb}},
           'band': {str(L): {k: round(v, 3) for k, v in band[L].items()}
                    for L in band},
           'L34': {k: round(v, 3) for k, v in r34.items()},
           'gates': {'G_LL1_any_max': g1, 'G_LL1_any_med': g1_med,
                     'G_LL2_delta': g2},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'VERDICT: {verdict} elapsed={time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
