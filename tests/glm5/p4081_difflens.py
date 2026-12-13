"""P4081 GLM differential norm-lens recheck (zero GPU, light memory).

P4079 found entity lexical traces in the ISA/BASE states under the real
readout path (norm-lens), carried EQUALLY by both states (delta~0).
P4070 found the ISA-BASE differential carries no entity lexical trace
(raw projection). This phase closes the loop: does the differential,
after the same norm-lens conversion, show entity lexical readout?
Prediction: NO (the entity component cancels in the contrast).

Stages: selftest | main
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4081_difflens'
SEED = 4081
TEST_LAYERS = (33, 34, 36, 37, 38)
# P4070 frozen op anchor (raw differential, L34)
A_Z_OWN = (-0.093, -0.253)
# P4079 frozen norm-lens L34 ISA-state anchor
A_LL_ZISA = 2.098


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    log('selftest begin')
    import p4070_entitycirc as P70
    import p4075_lexstate as P75
    import p4079_llens as P79
    r79 = json.loads((ROOT / 'tests/glm5/result/p4079_llens/'
                      'report_main.json').read_text(encoding='utf-8'))
    assert abs(r79['band']['34']['z_isa'] - A_LL_ZISA) < 0.05, \
        f'P4079 L34 z_isa readback {r79["band"]["34"]["z_isa"]}'
    log(f'trap2 P4079 norm-lens anchor readback PASS '
        f'(L34 z_isa={r79["band"]["34"]["z_isa"]})')
    log('selftest PASS (trap1 = main-stage G-A1 raw differential anchor)')


def run_main():
    t0 = time.time()
    log('main begin (zero GPU, light memory)')
    import p4070_entitycirc as P70
    import p4075_lexstate as P75
    import p4079_llens as P79
    m, idx, e2c, es, classes, ce = P70.load_data()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    W32 = P70.load_lmhead()
    wids = P70.entity_vocab(tok, es)
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')
    w, eps = P79.load_norm_w()

    # G-A1: raw differential anchor (P4070 op recipe at L34)
    h = np.asarray(st34 := st24[P75.MAIN_L], dtype=np.float64)
    isa = np.stack([h[idx[f'Q0ISA|{e}']] for e in es])
    base = np.stack([h[idx[f'Q0BASE|{e}']] for e in es])
    ops = isa - base
    ops = ops / np.linalg.norm(ops, axis=1, keepdims=True)
    rng = np.random.default_rng(SEED)
    z_own = P75.state_z(ops, W32, Wsets, rng)
    zi, zb = float(np.median(z_own)), float(np.mean(z_own))
    g_a1 = abs(zi - A_Z_OWN[0]) < 0.05 and abs(zb - A_Z_OWN[1]) < 0.05
    log(f'G-A1 raw differential z_own med={zi:.3f} mean={zb:.3f} '
        f'vs frozen {A_Z_OWN} pass={g_a1}')
    assert g_a1, 'raw differential anchor mismatch'

    # main: norm-lens differential, TEST_LAYERS
    band = {}
    for L in TEST_LAYERS:
        h = np.asarray(st24[L], dtype=np.float64)
        isa = np.stack([h[idx[f'Q0ISA|{e}']] for e in es])
        base = np.stack([h[idx[f'Q0BASE|{e}']] for e in es])
        ops = isa - base
        ops = P79.rmsnorm(ops, w, eps)
        ops = ops / np.linalg.norm(ops, axis=1, keepdims=True)
        rng = np.random.default_rng(SEED + L)
        z_own = P75.state_z(ops, W32, Wsets, rng)
        band[L] = dict(z_med=float(np.median(z_own)),
                       z_max=float(np.max(z_own)),
                       z_mean=float(np.mean(z_own)))
        log(f'L{L}: diff norm-lens z med={band[L]["z_med"]:.2f} '
            f'max={band[L]["z_max"]:.2f}')

    g_d1 = all(band[L]['z_med'] < 2.0 for L in TEST_LAYERS)
    verdict = ('CONTRAST_CHANNEL_CLEAN' if g_d1
               else 'CONTRAST_CHANNEL_LEAKS')
    res = {'meta': {'phase': 4081, 'layers': list(TEST_LAYERS),
                    'trap_A_raw': {'z_med': zi, 'z_mean': zb}},
           'band': {str(L): {k: round(v, 3) for k, v in band[L].items()}
                    for L in band},
           'gates': {'G_A1': g_a1, 'G_D1_clean': g_d1},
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
