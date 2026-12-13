# -*- coding: utf-8 -*-
"""P4083 entity lexical layer-wise tracking: residual vs rewrite (zero GPU).

M1 full-band z profile (L0-39, norm-lens, shared null),
M2 adjacent-layer lexical-mode cosine continuity,
M3 jump detection on delta-z, M4 onset localization.
Reuses P4079 real-readout machinery (final RMSNorm -> lm_head).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4083_lextrack'
SEED = 4083
N_RAND = 2000
Z_ANCH = {'L20_isa': 0.912, 'L34_isa': 2.100, 'L20_base': 0.796}
ANCH_TOL = 0.08


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_norm_w():
    f = ROOT / 'models/hf/glm4-9b-chat-hf/model-00004-of-00004.safetensors'
    from safetensors import safe_open
    with safe_open(str(f), framework='pt') as sf:
        w = sf.get_tensor('model.norm.weight').float().numpy()
    cfg = json.loads((f.parent / 'config.json').read_text(encoding='utf-8'))
    return w, float(cfg['rms_norm_eps'])


def rmsnorm(h, w, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def make_rand_dirs(n, seed):
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n, 4096))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    return R  # float64: P75.state_z projects in float64 then casts


def pct_null_precompute(R, W32, Wsets, chunk=400):
    """Same algorithm as P75.state_z's null branch, chunked for memory.
    Returns pct_null (N_RAND, n_entities)."""
    V = W32.shape[0]
    out = np.empty((R.shape[0], len(Wsets)), dtype=np.float64)
    for s in range(0, R.shape[0], chunk):
        Rc = R[s:s + chunk]
        U = (Rc @ W32.T).astype(np.float32)
        ordm = np.argsort(U, axis=1)
        rankm = np.empty(U.shape, dtype=np.int32)
        np.put_along_axis(rankm, ordm,
                          np.arange(V, dtype=np.int32)[None, :], axis=1)
        for i, ids in enumerate(Wsets):
            out[s:s + chunk, i] = rankm[:, ids].mean(axis=1) / V
    return out


def z_from_U(U_rows, Wsets, pct_null):
    """U_rows: (n, V) logits; pct_null: (N_RAND, n_entities).
    Matches P75.state_z per-entity formula exactly."""
    zs = []
    for i, ids in enumerate(Wsets):
        lg = U_rows[i]
        po = float(np.mean([int((lg < lg[t]).sum()) for t in ids])) / \
            lg.shape[0]
        mu, sd = pct_null[:, i].mean(), pct_null[:, i].std() + 1e-12
        zs.append((po - mu) / sd)
    return zs


def lex_mode_cos(U_a, U_b, Wsets):
    """Adjacent-layer lexical-mode cosine, per entity.
    U_*: (n_entities, V) logit rows. mode_i = row_i[ids] - row_i[all_ids].mean."""
    all_ids = np.unique(np.concatenate(Wsets))
    cs = []
    for i, ids in enumerate(Wsets):
        ma = U_a[i, ids] - U_a[i, all_ids].mean(axis=0)
        mb = U_b[i, ids] - U_b[i, all_ids].mean(axis=0)
        na, nb = np.linalg.norm(ma), np.linalg.norm(mb)
        if na < 1e-12 or nb < 1e-12:
            cs.append(np.nan)
        else:
            cs.append(float(ma @ mb / (na * nb)))
    return cs


def run_selftest():
    log('selftest begin')
    import p4070_entitycirc as P70
    import p4075_lexstate as P75
    # trap1: rmsnorm numeric
    out = rmsnorm(np.array([[3.0, 4.0]]), np.array([1.0, 2.0]), 0.0)
    exp = np.array([[3.0 / np.sqrt(12.5), 8.0 / np.sqrt(12.5)]])
    assert np.allclose(out, exp), f'trap1 rmsnorm {out}'
    log('trap1 rmsnorm numeric PASS')

    # synthetic world: 8 entities, 3 tokens each (like P75 selftest)
    rng = np.random.default_rng(SEED)
    W32 = P70.load_lmhead()
    H = W32.shape[1]
    es = [f'ent{i}' for i in range(8)]
    W = W32.copy()
    Wsets, dirs = [], []
    for i, e in enumerate(es):
        tid = 1000 + i * 10
        d = rng.standard_normal(H)
        d /= np.linalg.norm(d)
        dirs.append(d)
        W[tid] = d
        W[tid + 1] = d + 0.05 * rng.standard_normal(H)
        W[tid + 1] /= np.linalg.norm(W[tid + 1])
        W[tid + 2] = d + 0.05 * rng.standard_normal(H)
        W[tid + 2] /= np.linalg.norm(W[tid + 2])
        Wsets.append(np.asarray([tid, tid + 1, tid + 2], dtype=int))

    R = make_rand_dirs(N_RAND, SEED)
    log('trap-B: fast_z vs P75.state_z on shared dirs')
    D = np.stack(dirs)
    Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
    U = (Dn @ W.T).astype(np.float32)
    zs_fast = z_from_U(U, Wsets,
                       pct_null_precompute(R, W, Wsets))
    zs_ref = P75.state_z(Dn, W, Wsets, np.random.default_rng(SEED))
    # P75.state_z draws R itself with seed -> identical dirs as ours
    R2 = np.random.default_rng(SEED).standard_normal((N_RAND, H))
    assert np.allclose(R, (R2 / np.linalg.norm(R2, axis=1,
                                           keepdims=True)), atol=1e-6), \
        'trap-B rand dirs mismatch (P75 uses H=4096 seed draw)'
    dmax = float(np.max(np.abs(np.array(zs_fast) - np.array(zs_ref))))
    assert dmax < 1e-9, f'trap-B fast/ref mismatch {dmax}'
    log(f'trap-B fast_z==state_z PASS (max diff {dmax:.2e})')

    # trap-C: synthetic continuity, 4 layers x 8 entities,
    # direction switch (entity i -> entity i+1's dir) at layer 2
    seq = []
    for L in range(4):
        src = dirs if L < 2 else [dirs[(i + 1) % 8] for i in range(8)]
        seq.append(np.stack([
            (3.0 + L) * (src[i] / np.linalg.norm(src[i]))
            for i in range(8)]))
    Us = [(seq[L] @ W.T).astype(np.float32) for L in range(4)]
    c01 = float(np.median(lex_mode_cos(Us[0], Us[1], Wsets)))
    c12 = float(np.median(lex_mode_cos(Us[1], Us[2], Wsets)))
    assert c01 > 0.99, f'trap-C same-dir cos {c01}'
    assert c12 < 0.5, f'trap-C switch cos {c12}'
    log(f'trap-C continuity PASS (c01={c01:.3f} c12={c12:.3f})')

    # trap-D: jump detection
    zp = np.array([0.5, 0.6, 0.55, 0.6, 4.5, 4.6, 4.55])
    dz = np.diff(zp)
    mad = np.median(np.abs(dz - np.median(dz))) + 1e-12
    jumps = [i for i in range(len(dz))
             if abs(dz[i]) > 3 * mad]
    assert 3 in jumps and len(jumps) == 1, f'trap-D jumps {jumps}'
    log(f'trap-D jump detection PASS (jumps at {jumps})')
    log('selftest ALL PASS')


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    import p4070_entitycirc as P70
    m, idx, e2c, es, classes, ce = P70.load_data()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    W32 = P70.load_lmhead()
    wids = P70.entity_vocab(tok, es)
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    nt = [len(s) for s in Wsets]
    log(f'entities={len(es)} tokens/entity min={min(nt)} max={max(nt)}')
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')
    w, eps = load_norm_w()
    NL = st24.shape[0]

    R = make_rand_dirs(N_RAND, SEED)
    log('precomputing shared null (chunked)...')
    pct_null = pct_null_precompute(R, W32, Wsets)
    log(f'null ready: {pct_null.shape}')

    prof = {}
    cosIsa, cosBase = {}, {}
    prev_U_isa = prev_U_base = None
    for L in range(NL):
        h = np.asarray(st24[L], dtype=np.float64)
        isa = np.stack([h[idx[f'Q0ISA|{e}']] for e in es])
        base = np.stack([h[idx[f'Q0BASE|{e}']] for e in es])
        isa = rmsnorm(isa, w, eps)
        base = rmsnorm(base, w, eps)
        isa /= np.linalg.norm(isa, axis=1, keepdims=True)
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        U_isa = (isa @ W32.T).astype(np.float32)
        U_base = (base @ W32.T).astype(np.float32)
        zi = z_from_U(U_isa, Wsets, pct_null)
        zb = z_from_U(U_base, Wsets, pct_null)
        prof[L] = {'z_isa': float(np.median(zi)),
                   'z_isa_max': float(np.max(zi)),
                   'z_base': float(np.median(zb)),
                   'delta': float(np.median(np.array(zi) - np.array(zb)))}
        if prev_U_isa is not None:
            cosIsa[L] = float(np.nanmedian(
                lex_mode_cos(prev_U_isa, U_isa, Wsets)))
            cosBase[L] = float(np.nanmedian(
                lex_mode_cos(prev_U_base, U_base, Wsets)))
        prev_U_isa, prev_U_base = U_isa, U_base
        log(f"L{L}: z_isa={prof[L]['z_isa']:.2f} "
            f"z_base={prof[L]['z_base']:.2f} "
            f"delta={prof[L]['delta']:.2f}"
            + (f" cosIsa={cosIsa[L]:.3f} cosBase={cosBase[L]:.3f}"
               if L > 0 else ''))

    # anchors vs P4079 (independent null per layer there; tol 0.08)
    anch = {'L20_isa': prof[20]['z_isa'], 'L34_isa': prof[34]['z_isa'],
            'L20_base': prof[20]['z_base']}
    anch_ok = {k: abs(anch[k] - Z_ANCH[k]) < ANCH_TOL for k in Z_ANCH}
    log(f'anchors: { {k: round(v,3) for k,v in anch.items()} } ok={anch_ok}')

    # M3 jump detection on isa profile
    zseq = np.array([prof[L]['z_isa'] for L in range(NL)])
    dz = np.diff(zseq)
    mad = np.median(np.abs(dz - np.median(dz))) + 1e-12
    jumps = [int(i) for i in range(len(dz)) if abs(dz[i]) > 3 * mad]
    # M4 onset
    onset = next((L for L in range(NL) if prof[L]['z_isa'] >= 1.5), None)
    # P2 continuity
    cosv = np.array([cosIsa[L] for L in sorted(cosIsa)])
    p2 = bool(np.median(cosv) > 0.9)
    cosmin = float(np.min(cosv))
    cosminL = int(np.argmin(cosv)) + 1
    p1 = onset is not None and onset <= 10
    p3 = len(jumps) <= 1 and cosmin >= 0.7
    if p1 and p2 and p3:
        verdict = 'CUMULATIVE_RESIDUAL'
    elif p2 and p3 and onset is not None and onset >= 20:
        verdict = 'LATE_ACCUMULATION'
    elif (cosmin < 0.7) or len(jumps) >= 2:
        verdict = 'REWRITE_EVENTS'
    else:
        verdict = 'MIXED'
    log(f'onset={onset} cosmed={np.median(cosv):.3f} cosmin={cosmin:.3f}'
        f'@L{cosminL} jumps={jumps} p1={p1} p2={p2} p3={p3}')
    log(f'VERDICT: {verdict} elapsed={time.time() - t0:.0f}s')
    rep = {'meta': {'phase': 4083, 'n_entities': len(es), 'N_RAND': N_RAND,
                    'seed': SEED, 'eps': eps,
                    'tokens_per_entity': {'min': min(nt), 'max': max(nt)}},
           'anchors': {'expected': Z_ANCH, 'observed': {k: round(v, 4)
                       for k, v in anch.items()}, 'ok': anch_ok},
           'profile': {str(L): {k: round(v, 3) for k, v in prof[L].items()}
                       for L in prof},
           'cos_isa': {str(L): round(v, 4) for L, v in cosIsa.items()},
           'cos_base': {str(L): round(v, 4) for L, v in cosBase.items()},
           'stats': {'onset': onset, 'cos_med': float(np.median(cosv)),
                     'cos_min': cosmin, 'cos_min_layer': cosminL,
                     'jumps': jumps},
           'predictions': {'P1_onset<=10': p1, 'P2_cos>0.9': p2,
                           'P3_smooth': p3},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    (run_selftest if a.stage == 'selftest' else run_main)()
