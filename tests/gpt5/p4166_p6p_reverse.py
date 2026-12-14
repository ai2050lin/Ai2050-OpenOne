"""P4166: P6p reverse rerun (DEBT #1) - is the A/B g_self gap a pos0-spike
dilution artifact?

Audit 3950 s4: P6p (3924) narrative "tokenization composition carries the
vocab gain" points opposite to the token statistics (A has MORE single-token
words yet HIGHER g_self).  Prime suspect: pos0 spike dilution ratio (P3952
G1: pos0 = V discharge, content-free; A g_self variance share 0.8465 from
pos0).  This phase reruns the ISO0 arm under two artifact-removal regimes:
  NP32    - neutral prefix moves entities off pos0 (P3953 protocol)
  ISO0-MT - multi-token-only subsets equalize the dilution ratio
Bare (embed lookup) r recomputed offline per subset (P6o recipe).
PREREG_v1 frozen before main.  GPU serial.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine                    # noqa: E402
import p6c_isa_expanded as p6c                   # noqa: E402
import p6h_seed_replication as p6h               # noqa: E402
from p6a_isa_first import r_between, entity_mean  # noqa: E402
from p6h_seed_replication import capture_fixed   # noqa: E402

OUT = Path(HERE / 'result' / 'p4166_p6p_reverse')
OUT.mkdir(parents=True, exist_ok=True)
LAYERS = (2,)
NP_N = 32
NP_SENT = '今天天气很好，人们正常工作和生活，街道上十分热闹。'  # P3953 verbatim
CELLS = {'A': p6c, 'B': p6h}
FROZEN = {'A': {'r_bare': 0.3200, 'r_iso0': 0.3887},
          'B': {'r_bare': 0.3680, 'r_iso0': 0.3959}}      # P6p/P6o frozen
OLD_GAP = 0.041
GAP_GATE = 0.0205          # half of old gap (PREREG G-V1/G-V2)
G_V0_TOL = 0.02
SEED = 4166

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def make_prefix(tok, n_tokens):
    ids = tok.encode(NP_SENT, add_special_tokens=False)
    out = []
    while len(out) < n_tokens:
        out.extend(ids)
    out = out[:n_tokens]
    text = tok.decode(out)
    assert tok.encode(text, add_special_tokens=False) == out, 'roundtrip'
    return text


def bare_vecs(model, words):
    tok = model.tok
    W = model.decoder.embed_tokens.weight.detach().cpu().float().numpy()
    vs = []
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        assert ids, w
        vs.append(W[ids].mean(0))
    return np.stack(vs)


def r_of_label(vecs, labels):
    return float(r_between(vecs, list(labels), sorted(set(labels))))


def r_of(states, esp, labels):
    """states = Hs_span[L]: list of (len(sp_i), W) per-row span arrays."""
    em = entity_mean(states, esp)
    return float(r_between(em, list(labels), sorted(set(labels))))


def vocab_entities(mod, tok, mt_only=False):
    ents, labels = [], []
    l1n = []
    for g, cs in mod.GROUPS.items():
        for c, es in cs.items():
            li = len(l1n)
            l1n.append(c)
            for e in es:
                if mt_only and len(tok.encode(e, add_special_tokens=False)) < 2:
                    continue
                ents.append(e)
                labels.append(li)
    return ents, labels, len(l1n)


def run_arm(model, prompts, esp, labels):
    H = capture_fixed(model, prompts, esp, esp, LAYERS)[0]
    return r_of(H[2], esp, labels)


def run_selftest():
    # CPU: subset logic + prefix roundtrip identity + local entity_mean
    rng = np.random.RandomState(SEED)
    H = [rng.standard_normal((3 + i, 8)).astype(np.float32) for i in range(6)]
    esp = [list(range(3 + i)) for i in range(6)]
    em = entity_mean(H, esp)
    assert em.shape == (6, 8)
    assert np.allclose(em[0], H[0].mean(0)), 'span mean wrong'
    log('selftest CPU PASS (entity_mean span logic)')
    # GPU: NP prefix + one small capture + bare offline r finite
    model = Engine()
    tok = model.tok
    pref = make_prefix(tok, NP_N)
    ents, labels, n_cls = vocab_entities(p6c, tok)
    assert n_cls == 16 and len(ents) > 0
    mt, mt_lab, n_cls_mt = vocab_entities(p6c, tok, mt_only=True)
    assert 0 < len(mt) < len(ents), 'MT subset degenerate'
    log(f'A subset: ents={len(ents)} MT={len(mt)} classes {n_cls}->{n_cls_mt}')
    p0 = [pref + e for e in ents[:8]]
    ne = [len(tok.encode(e, add_special_tokens=False)) for e in ents[:8]]
    esp0 = [list(range(NP_N, NP_N + n)) for n in ne]
    r = run_arm(model, p0, esp0, labels[:8])
    assert np.isfinite(r), 'NP capture r not finite'
    bv = bare_vecs(model, ents[:8])
    assert bv.shape == (8, model.decoder.embed_tokens.weight.shape[-1])
    log('selftest GPU PASS (NP32 capture + bare embed offline)')
    model.close()
    return True


def run_main():
    t0 = time.time()
    model = Engine()
    report = {'phase': 4166, 'seed': SEED, 'np_n': NP_N,
              'np_sent': NP_SENT, 'vocabs': {}, 'gates': {}}
    for tag, mod in CELLS.items():
        ents, labels, n_cls = vocab_entities(mod, model.tok)
        ents_mt, labels_mt, n_cls_mt = vocab_entities(mod, model.tok,
                                                      mt_only=True)
        vrep = {'n_ent': len(ents), 'n_ent_mt': len(ents_mt),
                'n_cls_mt': n_cls_mt}
        # single-token share (audit statistic)
        n_single = sum(1 for e in ents
                       if len(model.tok.encode(e, add_special_tokens=False)) == 1)
        vrep['single_token_share'] = round(n_single / len(ents), 3)

        # arm 1: ISO0 (replication anchor)
        esp0 = [list(range(len(model.tok.encode(e, add_special_tokens=False))))
                for e in ents]
        r_iso0 = run_arm(model, ents, esp0, labels)
        # arm 2: NP32
        pref = make_prefix(model.tok, NP_N)
        ne = [len(model.tok.encode(e, add_special_tokens=False))
              for e in ents]
        esp_np = [list(range(NP_N, NP_N + n)) for n in ne]
        r_np = run_arm(model, [pref + e for e in ents], esp_np, labels)
        # arm 3: ISO0-MT
        esp_mt = [list(range(len(model.tok.encode(e, add_special_tokens=False))))
                  for e in ents_mt]
        r_iso0_mt = run_arm(model, ents_mt, esp_mt, labels_mt)
        # arm 4: NP32-MT
        ne_mt = [len(model.tok.encode(e, add_special_tokens=False))
                 for e in ents_mt]
        esp_npmt = [list(range(NP_N, NP_N + n)) for n in ne_mt]
        r_np_mt = run_arm(model, [pref + e for e in ents_mt], esp_npmt,
                          labels_mt)
        # bare offline per subset
        r_bare = r_of_label(bare_vecs(model, ents), labels)
        r_bare_mt = r_of_label(bare_vecs(model, ents_mt), labels_mt)

        vrep['r'] = {'iso0': round(r_iso0, 4), 'np32': round(r_np, 4),
                     'iso0_mt': round(r_iso0_mt, 4), 'np32_mt': round(r_np_mt, 4),
                     'bare_sub': round(r_bare, 4), 'bare_sub_mt': round(r_bare_mt, 4)}
        vrep['g_self'] = {'iso0': round(r_iso0 - r_bare, 4),
                          'np32': round(r_np - r_bare, 4),
                          'iso0_mt': round(r_iso0_mt - r_bare_mt, 4),
                          'np32_mt': round(r_np_mt - r_bare_mt, 4)}
        report['vocabs'][tag] = vrep
        log(f'{tag}: iso0={r_iso0:.4f} np32={r_np:.4f} '
            f'iso0_mt={r_iso0_mt:.4f} np32_mt={r_np_mt:.4f} '
            f'bare_sub={r_bare:.4f} bare_sub_mt={r_bare_mt:.4f}')
    model.close()

    A, B = report['vocabs']['A'], report['vocabs']['B']
    # G-V0 anchor
    d0 = abs(A['r']['iso0'] - FROZEN['A']['r_iso0'])
    d1 = abs(B['r']['iso0'] - FROZEN['B']['r_iso0'])
    g_v0 = bool(d0 < G_V0_TOL and d1 < G_V0_TOL)
    report['gates']['G_V0'] = {'delta_A': round(d0, 4), 'delta_B': round(d1, 4),
                               'pass': g_v0}
    # gaps
    gaps = {}
    for arm in ('iso0', 'np32', 'iso0_mt', 'np32_mt'):
        gaps[arm] = round(A['g_self'][arm] - B['g_self'][arm], 4)
    report['gaps_A_minus_B'] = gaps
    g_np = bool(abs(gaps['np32']) < GAP_GATE)
    g_mt = bool(abs(gaps['iso0_mt']) < GAP_GATE)
    report['gates']['G_V1_np'] = {'gap': gaps['np32'], 'pass_dilution': g_np}
    report['gates']['G_V2_mt'] = {'gap': gaps['iso0_mt'],
                                  'pass_dilution': g_mt}
    dilution = g_np or g_mt
    verdict = ('P6P_REVERSE_DILUTION_DOMINANT' if dilution
               else 'P6P_REVERSE_GAP_REAL')
    verdict += f"_NP{'dil' if g_np else 'real'}_MT{'dil' if g_mt else 'real'}"
    if not g_v0:
        verdict += '|V0_FAIL'
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)

    with open(OUT / 'report_main.json', 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    with open(OUT / 'main_console.log', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    log(f'VERDICT: {verdict} ({report["elapsed_s"]}s)')
    log(f'gaps A-B: {gaps}')
    return True


if __name__ == '__main__':
    ap = __import__('argparse').ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
