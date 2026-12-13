"""P4075 entity identity lexical readability of ISA states (zero GPU).
P4070 showed entity identity is NOT readable from the ISA-BASE
differential. Here: is it readable from the raw ISA state itself
(Q0ISA direction via lm_head, P4048 frozen recipe), and how does it
compare to the BASE state?

Stages: selftest | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/glm5')]
RES = ROOT / 'tests/glm5/result/p4075_lexstate'
SEED = 4075
N_RAND = 2000
MAIN_L = 34
A_Z_OWN_MED = -0.09
A_Z_OWN_MEAN = -0.25


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def state_z(D, W32, Wsets, rng):
    """D: (n,H) unit dirs; returns per-entity z of mean-token pct."""
    V = W32.shape[0]
    R = rng.standard_normal((N_RAND, W32.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    U_null = (R @ W32.T).astype(np.float32)
    ordm = np.argsort(U_null, axis=1)
    rankm = np.empty(U_null.shape, dtype=np.int32)
    np.put_along_axis(rankm, ordm,
                      np.arange(V, dtype=np.int32)[None, :], axis=1)
    del ordm
    pct_null = np.stack([rankm[:, ids].mean(axis=1).astype(np.float64)
                         / V for ids in Wsets], axis=1)
    del U_null, rankm
    U = (D @ W32.T).astype(np.float32)
    zs = []
    for i, ids in enumerate(Wsets):
        lg = U[i]
        po = float(np.mean([int((lg < lg[t]).sum()) for t in ids])) / V
        mu, sd = pct_null[:, i].mean(), pct_null[:, i].std() + 1e-12
        zs.append((po - mu) / sd)
    return zs


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    import p4070_entitycirc as P70
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH))
    W32 = P70.load_lmhead()
    H = W32.shape[1]
    V = W32.shape[0]
    es = [f'ent{i}' for i in range(8)]
    W = W32.copy()
    Wsets = []
    rows = []
    for i, e in enumerate(es):
        tid = 1000 + i * 10
        W[tid] = rng.standard_normal(H)
        W[tid] /= np.linalg.norm(W[tid])
        rows.append(W[tid].copy())
        Wsets.append(np.asarray([tid, tid + 1, tid + 2], dtype=int))
        for j in (1, 2):
            r = W[tid] + 0.05 * rng.standard_normal(H)
            W[tid + j] = r / np.linalg.norm(r)
    D = np.stack([r / np.linalg.norm(r) for r in rows])
    zs = state_z(D, W, Wsets, rng)
    assert min(zs) > 2.0 and all(z > 0 for z in zs), f'trap1 z={zs}'
    log(f'trap1 synthetic recovery PASS (min z={min(zs):.1f})')
    log('selftest ALL PASS (trap-A = main-stage anchor)')


def run_main():
    log('main begin (zero GPU)')
    import p4070_entitycirc as P70
    from transformers import AutoTokenizer
    m, idx, e2c, es, classes, ce = P70.load_data()
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH))
    W32 = P70.load_lmhead()
    wids = P70.entity_vocab(tok, es)
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')

    # trap-A: P4070 op pipeline anchor at L34
    r70 = P70.analyze_L(st24, idx, e2c, es, classes, ce, wids, W32,
                        MAIN_L)
    assert abs(r70['z_own'][0] - A_Z_OWN_MED) < 0.05, \
        f"trap-A z_own med {r70['z_own'][0]} vs {A_Z_OWN_MED}"
    assert abs(r70['z_own'][1] - A_Z_OWN_MEAN) < 0.05, \
        f"trap-A z_own mean {r70['z_own'][1]} vs {A_Z_OWN_MEAN}"
    log(f"trap-A P4070 op anchor PASS (z_own={r70['z_own']})")

    band = {}
    for L in range(20, 39):
        h = np.asarray(st24[L], dtype=np.float64)
        isa = np.stack([h[idx[f'Q0ISA|{e}']] for e in es])
        base = np.stack([h[idx[f'Q0BASE|{e}']] for e in es])
        isa = isa / np.linalg.norm(isa, axis=1, keepdims=True)
        base = base / np.linalg.norm(base, axis=1, keepdims=True)
        rng = np.random.default_rng(SEED + L)
        z_isa = state_z(isa, W32, Wsets, rng)
        rng = np.random.default_rng(SEED + L)
        z_base = state_z(base, W32, Wsets, rng)
        zi = float(np.median(z_isa))
        zb = float(np.median(z_base))
        dz = float(np.median(np.array(z_isa) - np.array(z_base)))
        band[L] = dict(z_isa=zi, z_base=zb, delta=dz,
                       z_isa_min=float(np.min(z_isa)))
        log(f'L{L}: z_isa med={zi:.2f} z_base med={zb:.2f} '
            f'delta={dz:.2f}')

    r34 = band[MAIN_L]
    g_l1 = r34['z_isa'] >= 2.0
    if not g_l1:
        cls = 'NA'
    elif r34['z_isa'] - r34['z_base'] >= 1.0:
        cls = 'ISA_AMPLIFIED'
    elif r34['z_base'] >= 2.0 and abs(r34['delta']) < 1.0:
        cls = 'CARRIED'
    elif r34['z_base'] < 1.0:
        cls = 'ISA_SPECIFIC'
    else:
        cls = 'CARRIED'
    verdict = (f'{"ENTITY_LEXICAL_IN_ISA" if g_l1 else "NOT_READABLE"}'
               f'_{cls}')
    res = {'meta': {'phase': 4075, 'layer': MAIN_L,
                    'n_entities': len(es), 'n_rand': N_RAND},
           'band': {str(L): {k: round(v, 3) for k, v in band[L].items()}
                    for L in band},
           'L34': {k: round(v, 3) for k, v in band[MAIN_L].items()},
           'gates': {'G_L1_in_isa': bool(g_l1), 'class': cls},
           'verdict': verdict}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
