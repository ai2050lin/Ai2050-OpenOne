# -*- coding: utf-8 -*-
"""P4048: semantic readout of the common class-jump axis (zero GPU).

Recompute per-layer axis (SVD Vt[0] of 12xH op matrix, 4047口径),
project onto lm_head, test enrichment of class-word tokens in
top-100 positive projections against a random-direction null.
Gates: G-B1 enrichment, G-B2 random-control trap, G-B3 4047
persistence consistency trap.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4048_readout'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
SRC47 = ROOT / 'tests/glm5/result/p4047_axis'
TOK_PATH = ROOT / 'models/hf/glm4-9b-chat-hf'
LM_FILE = TOK_PATH / 'model-00004-of-00004.safetensors'
LM_KEY = 'lm_head.weight'
CLOSED = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器',
          '影音电器', '制冷电器']
DECOUPLED = ['弦乐器', '打击乐器', '管乐器', '键盘乐器']
N_RAND = 2000
SEED = 48


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_ops():
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys24 = sorted(mat24['sentences'].keys())
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    e2c = {p['e']: p['c'] for p in mat24['pairs']}
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    c2g = mat30['c2g']
    classes = sorted(c2g)
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    i24 = {k: i for i, k in enumerate(keys24)}
    i30 = {k: i for i, k in enumerate(keys30)}
    nL = st24.shape[0]
    ent, ops, mus = {}, {}, {}
    for L in range(nL):
        h24 = np.asarray(st24[L], dtype=np.float64)
        h30 = np.asarray(st30[L], dtype=np.float64)
        ent[L], ops[L] = {}, {}
        for c in classes:
            ent[L][c] = np.mean(
                [h24[i24[f'Q0ISA|{e}']] - h24[i24[f'Q0BASE|{e}']]
                 for e in ce[c]], axis=0)
            ops[L][c] = (h30[i30[f'CISA|{c}|{c2g[c]}']]
                         - h30[i30[f'CBASE|{c}|{c}']])
        mus[L] = h24.mean(axis=0)
    return ent, ops, mus, classes


def build_class_vocab():
    """Class-word token id set from frozen materials (p4035口径)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH), trust_remote_code=True)
    words = set()
    for src in [SRC24, ROOT / 'tests/glm5/result/p4031_lex',
                ROOT / 'tests/glm5/result/p4033_freq']:
        m = json.loads((src / 'materials.json').read_text(encoding='utf-8'))
        if 'pairs' in m:
            for pr in m['pairs']:
                words.add(pr['c'])
                words.add(pr['g'])
                words.add(pr['e'])
        if 'new' in m:
            for c, d in m['new'].items():
                words.add(c)
                words.update(d['entities'] if 'entities' in d else [d['e']])
                words.add(d.get('g', c))
    words |= set(CLOSED) | set(DECOUPLED)
    words = {w for w in words if w}
    ids = set()
    for w in sorted(words):
        ids.update(tok.encode(w, add_special_tokens=False))
    return words, sorted(ids), tok


def load_lmhead():
    """Full lm_head (V, H) float32, loaded once. bf16 via torch."""
    from safetensors.torch import safe_open
    with safe_open(str(LM_FILE), framework='pt') as f:
        W = f.get_tensor(LM_KEY)          # bf16 (V, H)
    return W.float().numpy()


def project(W32, dir4096):
    """lm_head @ dir -> (V,) float32."""
    return W32 @ np.asarray(dir4096, dtype=np.float32)


def enrichment_score(ids_sorted_desc, Wset, k=100):
    return int(sum(1 for t in ids_sorted_desc[:k] if t in Wset))


def perm_p(obs, rand_scores):
    return (1 + sum(1 for r in rand_scores if r >= obs)) / (1 + len(rand_scores))


def top_tokens(logits, tok, k=50):
    idx = np.argsort(-logits)[:k]
    return [(int(i), tok.decode([int(i)]), round(float(logits[i]), 4))
            for i in idx]


def selftest():
    log('selftest begin')
    rng = np.random.default_rng(48)
    H, Vn, ncls = 64, 4000, 60
    # trap 1: synthetic enrichment direction is detected
    U = rng.normal(size=(Vn, H)) / 10
    u = rng.normal(size=H)
    u /= np.linalg.norm(u)
    U[:ncls] += 0.8 * u            # signal ~ noise scale: only the u
                                   # direction itself over-samples class
                                   # rows; random directions must not
    Wset = set(range(ncls))
    logits = U @ u
    order = np.argsort(-logits)
    obs = enrichment_score(order, Wset)
    rand = []
    for _ in range(200):
        g = rng.normal(size=H)
        g /= np.linalg.norm(g)
        rand.append(enrichment_score(np.argsort(-(U @ g)), Wset))
    p1 = perm_p(obs, rand)
    assert obs >= 20 and p1 < 0.01, f'trap1 fail obs={obs} p={p1}'
    log(f'trap1 ok (obs={obs}, p={p1:.4f})')
    # trap 2: pure random direction is NOT flagged (on unmodified U')
    U2 = rng.normal(size=(Vn, H)) / 10
    g = rng.normal(size=H)
    g /= np.linalg.norm(g)
    obs2 = enrichment_score(np.argsort(-(U2 @ g)), Wset)
    rand2 = []
    for _ in range(200):
        g2 = rng.normal(size=H)
        g2 /= np.linalg.norm(g2)
        rand2.append(enrichment_score(np.argsort(-(U2 @ g2)), Wset))
    p2 = perm_p(obs2, rand2)
    assert p2 > 0.05, f'trap2 fail p={p2}'
    log(f'trap2 ok (p={p2:.3f})')
    # trap 3: 4047 persistence consistency
    ent, ops, mus, classes = load_ops()
    nL = len(ops)
    axis = {}
    for L in range(nL):
        M = np.stack([ops[L][c] for c in classes])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        axis[L] = Vt[0]
    pairs = [cos(axis[L1], axis[L2])
             for L1 in range(25, 40) for L2 in range(L1 + 1, 40)]
    pers = float(np.median(pairs))
    ref = json.loads((SRC47 / 'report_main.json').read_text(
        encoding='utf-8'))['axis_persistence_deep_med']
    d = abs(pers - ref)
    assert d < 1e-6, f'trap3 fail pers={pers} ref={ref} d={d}'
    log(f'trap3 ok (pers={pers:.6f} ref={ref:.6f})')
    # trap 4: cos identity
    a = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main():
    log('main begin (zero GPU)')
    t0 = time.time()
    W32 = load_lmhead()
    log(f'lm_head loaded {W32.shape} {time.time()-t0:.0f}s')
    ent, ops, mus, classes = load_ops()
    nL = len(ops)
    words, Wids, tok = build_class_vocab()
    Wset = set(Wids)
    log(f'class words={len(words)} token ids={len(Wids)}')

    # axes + sign normalization (positive = shared jump direction)
    axis = {}
    for L in range(nL):
        M = np.stack([ops[L][c] for c in classes])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        a = Vt[0].astype(np.float64)
        if cos(a, np.mean([ops[L][c] for c in classes], axis=0)) < 0:
            a = -a
        axis[L] = a

    # obs for all layers (descriptive); perms only for gated deep band
    res_layers = {}
    rand_pool = []
    for L in range(nL):
        lg = project(W32, axis[L])
        obs = enrichment_score(np.argsort(-lg), Wset)
        obs_neg = enrichment_score(np.argsort(lg), Wset)
        if 30 <= L < 40:
            rand = []
            rng = np.random.default_rng(SEED + L)
            for i in range(N_RAND):
                g = rng.normal(size=4096)
                g /= np.linalg.norm(g)
                rand.append(enrichment_score(
                    np.argsort(-project(W32, g)), Wset))
                if (i + 1) % 200 == 0:
                    log(f'  L{L} perm {i+1}/{N_RAND} '
                        f'elapsed={time.time()-t0:.0f}s')
            p = perm_p(obs, rand)
            rand_pool.extend(rand)
            res_layers[L] = {'obs': obs, 'obs_neg': obs_neg,
                             'p': round(p, 6),
                             'rand_med': float(np.median(rand)),
                             'top50_pos': top_tokens(lg, tok),
                             'top50_neg': top_tokens(-lg, tok)}
            log(f'L{L}: obs={obs} (neg {obs_neg}) rand_med='
                f'{np.median(rand):.1f} p={p:.4f}')
        else:
            res_layers[L] = {'obs': obs, 'obs_neg': obs_neg}
            log(f'L{L}: obs={obs} (neg {obs_neg}) [descriptive]')

    # gates
    deep = [res_layers[L]['p'] for L in range(30, 40)]
    g_b1 = bool(sum(1 for p in deep if p < 0.01) >= 8)
    frac_sig_rand = (sum(1 for r in rand_pool if r >= 1) /
                     max(len(rand_pool), 1))
    g_b2 = bool(frac_sig_rand <= 0.05)
    pers_ref = json.loads((SRC47 / 'report_main.json').read_text(
        encoding='utf-8'))['axis_persistence_deep_med']
    axis_raw = {}
    for L in range(nL):
        M = np.stack([ops[L][c] for c in classes])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        axis_raw[L] = Vt[0]
    pairs = [cos(axis_raw[L1], axis_raw[L2])
             for L1 in range(25, 40) for L2 in range(L1 + 1, 40)]
    pers = float(np.median(pairs))
    g_b3 = bool(abs(pers - pers_ref) < 1e-6)
    log(f'G-B1 deep p={deep} pass={g_b1}')
    log(f'G-B2 rand sig-frac={frac_sig_rand:.4f} pass={g_b2}')
    log(f'G-B3 pers={pers:.6f} ref={pers_ref:.6f} pass={g_b3}')

    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'n_rand': N_RAND, 'seed': SEED,
                 'class_words': len(words), 'class_token_ids': len(Wids)},
        'layers': {str(L): {k: v for k, v in d.items()
                            if k not in ('top50_pos', 'top50_neg')}
                   for L, d in res_layers.items()},
        'top50_deep_L35_pos': res_layers[35]['top50_pos'],
        'top50_deep_L35_neg': res_layers[35]['top50_neg'],
        'gates': {'G-B1': g_b1, 'G-B2': g_b2, 'G-B3': g_b3},
    }
    verdict = ('AXIS_SEMANTIC' if g_b1 and g_b2 and g_b3 else
               'AXIS_SYNTACTIC_LEAN' if not g_b1 and g_b2 and g_b3 else
               'AXIS_MIXED')
    report['verdict'] = verdict
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={verdict} gates={report["gates"]}')
    log(f'report -> {out} elapsed={time.time()-t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        log('smoke: lm_head load + 1 layer + 50 perms')
        ent, ops, mus, classes = load_ops()
        M = np.stack([ops[35][c] for c in classes])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        a = Vt[0].astype(np.float64)
        W32 = load_lmhead()
        lg = project(W32, a)
        log(f'smoke logits range [{lg.min():.2f},{lg.max():.2f}]')
        words, Wids, tok = build_class_vocab()
        Wset = set(Wids)
        rng = np.random.default_rng(1)
        t0 = time.time()
        rand = [enrichment_score(
            np.argsort(-project(W32, g / np.linalg.norm(g))), Wset)
            for g in (rng.normal(size=4096) for _ in range(50))]
        log(f'smoke 50 perms {time.time()-t0:.1f}s '
            f'rand med={np.median(rand):.1f}')
        log('smoke OK')
    else:
        main()
