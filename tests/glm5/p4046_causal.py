# -*- coding: utf-8 -*-
"""P4046: causal probe of gemma's reversal band (L8-12).

Layer-resolved intervention scan on gemma-3-4b-it: inject the class
operator extracted AT layer L back at layer L, read out the final-layer
alignment change with the own-class operator. If the reversal band's
operators are functional, same-arm effects at L12 are positive and
rand-beating; if the band is a functional break, effects vanish or
invert.
Gates: G-J1 L12 functional, G-J2 direction-specific dose, G-J3 rand
control, G-J4 consistency vs 4034.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4046_causal'
MAT20 = ROOT / 'tests/glm5/result/p4020_cone_src/materials.json'
SPEC = {'engine': 'kv_bf_gemma3', 'flow': 'sandwich',
        'n_layers': 34, 'batch': 48, 'label': 'gemma-3-4b-it'}
LAYERS = [2, 8, 12, 16, 20, 29]
L_FINAL = 33


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def block_step(model, layer, xb, ang, mask, width, flow):
    nn = xb.shape[0]
    q, k, v = model.qkv(layer, xb, ang)
    z = model.attention(layer, q, k, v, mask)
    z = z.reshape(nn, width, -1)
    pp = xb + layer.post_attention_layernorm(layer.self_attn.o_proj(z))
    h = layer.pre_feedforward_layernorm(pp)
    hh = model.mlp_hidden(layer, h)
    return pp + layer.post_feedforward_layernorm(layer.mlp.down_proj(hh))


def forward_states(model, sentences, inject_l=None, add_vecs=None,
                   dose=1.0):
    """Final-layer states at r1=width-2; optional injection entering
    block inject_l."""
    out = []
    pad = model.tok.pad_token_id
    NL = SPEC['n_layers']
    IL = SPEC['n_layers'] if inject_l is None else inject_l
    with model.t.no_grad():
        for st in range(0, len(sentences), SPEC['batch']):
            chunk = sentences[st:st + SPEC['batch']]
            vecs = (None if add_vecs is None
                    else add_vecs[st:st + SPEC['batch']])
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r1 = width - 2
            assert bool(vb[:, r1].all()), 'r1 not all content'
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(IL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
            if vecs is not None:
                vt = torch.from_numpy(np.ascontiguousarray(
                    np.asarray(vecs, dtype=np.float32))).to(xb.device)
                xb[range(nn), r1] += (dose * vt).to(xb.dtype)
                ang = model.rope(xb, pos)
            for b in range(IL, NL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
            out.append(xb[range(nn), r1].float().detach().cpu().numpy())
            print(f'packet {st // SPEC["batch"] + 1}', flush=True)
    return np.concatenate(out, axis=0)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def sign_test_pos(x):
    x = np.asarray(x, dtype=float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0, 0
    npos = int((x > 0).sum())
    from math import comb
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n * 2
    return min(1.0, p), npos


def selftest():
    log('selftest begin (no GPU)')
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(46)
    hid = 16
    # trap 1: LOEO removes entity-specific component
    # 3 synthetic entities; entity e2 has a huge private perturbation
    base = rng.normal(size=hid)
    base_b = rng.normal(size=hid)
    ents = ['x0', 'x1', 'x2']
    isa = {e: base + rng.normal(0, 0.05, hid) for e in ents}
    bas = {e: base_b + rng.normal(0, 0.05, hid) for e in ents}
    priv_vec = rng.normal(size=hid)
    isa['x0'] = isa['x0'] + 100.0 * priv_vec          # private to target
    target, mates = 'x0', ['x1', 'x2']
    op = ((isa[mates[0]] - bas[mates[0]])
          + (isa[mates[1]] - bas[mates[1]])) / 2
    # op uses only mates' sentences -> excludes target's private dir
    proj = float(np.dot(op, priv_vec) / np.linalg.norm(priv_vec))
    # noise floor: ||base-base_b||~5.7, random projection ~1.8;
    # a failed LOEO would show proj ~ 100
    assert np.linalg.norm(op) < 10.0 and abs(proj) < 3.0, (
        np.linalg.norm(op), proj)
    log('trap1 ok (LOEO excludes private)')
    # trap 2: cos identities
    a = rng.normal(size=16)
    assert abs(cos(a, a) - 1) < 2e-12
    # trap 3: sign test sanity
    p_all_pos, npos = sign_test_pos([1, 2, 3, 4, 5])
    assert p_all_pos < 0.07 and npos == 5
    p_mixed, _ = sign_test_pos([1, -1, 1, -1, 1, -1])
    assert p_mixed > 0.3
    # trap 4: 4020 key completeness
    mat = json.loads(MAT20.read_text(encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    t1isa = [k for k in keys if k.startswith('T1ISA|')]
    t1base = [k for k in keys if k.startswith('T1BASE|')]
    assert len(t1isa) == 36 and len(t1base) == 36, (len(t1isa), len(t1base))
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (4 traps)')


def main(smoke=False):
    t0 = time.time()
    log(f'main begin smoke={smoke}')
    mat = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    e2g = {p['e']: p['g'] for p in mat['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    if smoke:
        keep = classes[:4]
        es = [e for e in es if e2c[e] in keep]
    eng_mod = __import__(SPEC['engine'])
    model = eng_mod.Engine()
    with model.block(0) as layer:
        assert hasattr(layer, 'pre_feedforward_layernorm')
    assert max(LAYERS) < SPEC['n_layers']

    # ---- probe: 72 sentences, all-layer capture ----------------------
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE', e))
    log(f'probe forward {len(sents)} sents (all-layer)')
    pad = model.tok.pad_token_id
    NL = SPEC['n_layers']
    all_states = np.zeros((NL, len(sents),
                           model.decoder.embed_tokens.weight.shape[1]),
                          dtype=np.float32)
    with model.t.no_grad():
        for st in range(0, len(sents), SPEC['batch']):
            chunk = sents[st:st + SPEC['batch']]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r1 = width - 2
            assert bool(vb[:, r1].all())
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(NL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
                all_states[b, st:st + nn] = xb[range(nn), r1].float(
                ).detach().cpu().numpy()
            print(f'probe packet {st // SPEC["batch"] + 1}', flush=True)
    D = {keys[i]: all_states[:, i] for i in range(len(keys))}

    # ---- LOEO ops per layer ------------------------------------------
    ents_by_c = {c: sorted(e for e in es if e2c[e] == c) for c in classes}
    ops = {}
    for L in range(NL):
        for c in classes:
            ce = ents_by_c[c]
            for tgt in ce:
                mates = [x for x in ce if x != tgt]
                ops[(L, tgt)] = ((D[('ISA', mates[0])][L]
                                  - D[('BASE', mates[0])][L])
                                 + (D[('ISA', mates[1])][L]
                                    - D[('BASE', mates[1])][L])) / 2
    op_final = {e: ops[(L_FINAL, e)] for e in es}

    # baseline final states of the 36 injection sentences
    inj_sents = [f'{e}是一种{e2g[e]}。' for e in es]
    base_final = forward_states(model, inj_sents)
    cos_base = np.array([cos(base_final[i], op_final[e])
                         for i, e in enumerate(es)])

    # ---- intervention scan --------------------------------------------
    rng = np.random.default_rng(4046)
    hid = base_final.shape[1]
    scan = {}
    for L in LAYERS:
        op_med = float(np.median(
            [np.linalg.norm(ops[(L, e)]) for e in es]))
        # h_norm at L: probe of one BASE sentence up to block L
        ids, vb, pos, mask, width = build_batch(
            [model.tok.encode(f'{es[0]}是一种{e2c[es[0]]}。',
                              add_special_tokens=False)],
            pad, 'cuda')
        with model.t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(L):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
            h_norm = float(np.linalg.norm(
                xb[0, width - 2].float().detach().cpu().numpy()))
        alpha = op_med / max(h_norm, 1e-6)
        rand_v = {e: (lambda v: v / np.linalg.norm(v) * op_med)(
            rng.standard_normal(hid)) for e in es}
        arms = {}
        for arm in ('same', 'minus', 'rand'):
            vecs = []
            for e in es:
                if arm == 'same':
                    vecs.append(ops[(L, e)])
                elif arm == 'minus':
                    vecs.append(-ops[(L, e)])
                else:
                    vecs.append(rand_v[e])
            S = forward_states(model, inj_sents, inject_l=L,
                               add_vecs=vecs, dose=alpha)
            dc = np.array([cos(S[i], op_final[e]) - cos_base[i]
                           for i, e in enumerate(es)])
            arms[arm] = dc
            log(f'L{L} {arm}: med={float(np.median(dc)):+.4f} '
                f'(alpha={alpha:.4f})')
        scan[L] = {'alpha': alpha, 'op_med': op_med, 'h_norm': h_norm,
                   'same_med': float(np.median(arms['same'])),
                   'minus_med': float(np.median(arms['minus'])),
                   'rand_med': float(np.median(arms['rand'])),
                   'same_per_e': arms['same'].tolist(),
                   'minus_per_e': arms['minus'].tolist(),
                   'rand_per_e': arms['rand'].tolist()}

    # ---- gates ---------------------------------------------------------
    l12 = scan[12]
    p_j1, npos_j1 = sign_test_pos(l12['same_per_e'])
    g_j1 = bool(l12['same_med'] > 0 and p_j1 < 0.05)
    g_j2 = bool(l12['minus_med'] < 0
                and abs(l12['minus_med']) >= 0.5 * abs(l12['same_med']))
    g_j3 = bool(l12['same_med'] > l12['rand_med'])
    r34 = json.loads((ROOT / 'tests/glm5/result/p4034_xsteer/'
                      'report_main_gemma.json').read_text(
        encoding='utf-8'))
    ref_same = float(np.median(
        np.asarray(r34['sweep_delta_cos']['1.0']['same'], dtype=float)))
    ratio = scan[29]['same_med'] / ref_same if ref_same else float('nan')
    g_j4 = bool(0.5 <= ratio <= 2.0)
    others = [scan[L]['same_med'] for L in LAYERS if L != 12]
    valley_ratio = (l12['same_med'] / float(np.median(others))
                    if others and float(np.median(others)) != 0
                    else float('nan'))
    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'smoke': smoke, 'layers': LAYERS,
                 'n_entities': len(es), 'duration_s': round(time.time()
                                                            - t0, 1)},
        'scan': {str(L): {k: v for k, v in scan[L].items()}
                 for L in LAYERS},
        'cos_base_med': float(np.median(cos_base)),
        'ref_4034_same_med_dose1': ref_same, 'ratio_L29_vs_4034': ratio,
        'valley_ratio_L12': valley_ratio,
        'gates': {'G-J1': g_j1, 'G-J2': g_j2, 'G-J3': g_j3, 'G-J4': g_j4},
    }
    if g_j4:
        n = sum([g_j1, g_j2, g_j3])
        report['verdict'] = ('REVERSBAND_FUNCTIONAL_PASS' if n == 3 else
                             'REVERSBAND_PARTIAL' if n >= 1 else
                             'REVERSBAND_BROKEN')
    else:
        report['verdict'] = 'PIPELINE_ERROR_GJ4_FAIL'
    out = RES / ('report_smoke.json' if smoke else 'report_main.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={report["verdict"]} gates={report["gates"]} '
        f'valley_ratio={valley_ratio:.3f} ratio4034={ratio:.3f}')
    log(f'report -> {out}')


def run_g4():
    """G-J4 recompute with 4034-identical calibration: inject the
    FINAL-layer op into L29, dose = med||op_final|| / h_norm@L29."""
    t0 = time.time()
    log('g4 begin (4034-identical calibration)')
    mat = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in mat['pairs']}
    e2g = {p['e']: p['g'] for p in mat['pairs']}
    es = sorted(e2c)
    classes = sorted(set(e2c.values()))
    eng_mod = __import__(SPEC['engine'])
    model = eng_mod.Engine()
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE', e))
    pad = model.tok.pad_token_id
    NL = SPEC['n_layers']
    all_states = np.zeros((NL, len(sents),
                           model.decoder.embed_tokens.weight.shape[1]),
                          dtype=np.float32)
    with model.t.no_grad():
        for st in range(0, len(sents), SPEC['batch']):
            chunk = sents[st:st + SPEC['batch']]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r1 = width - 2
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(NL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
                all_states[b, st:st + nn] = xb[range(nn), r1].float(
                ).detach().cpu().numpy()
    D = {keys[i]: all_states[:, i] for i in range(len(keys))}
    ents_by_c = {c: sorted(e for e in es if e2c[e] == c) for c in classes}
    op_final = {}
    for c in classes:
        ce = ents_by_c[c]
        for tgt in ce:
            mates = [x for x in ce if x != tgt]
            op_final[tgt] = ((D[('ISA', mates[0])][L_FINAL]
                              - D[('BASE', mates[0])][L_FINAL])
                             + (D[('ISA', mates[1])][L_FINAL]
                                - D[('BASE', mates[1])][L_FINAL])) / 2
    op_med = float(np.median([np.linalg.norm(op_final[e]) for e in es]))
    ids, vb, pos, mask, width = build_batch(
        [model.tok.encode(f'{es[0]}是一种{e2c[es[0]]}。',
                          add_special_tokens=False)],
        pad, 'cuda')
    with model.t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(29):
            with model.block(b) as layer:
                xb = block_step(model, layer, xb, ang, mask, width,
                                SPEC['flow'])
        h_norm = float(np.linalg.norm(
            xb[0, width - 2].float().detach().cpu().numpy()))
    alpha = op_med / max(h_norm, 1e-6)
    log(f'g4: op_med={op_med:.2f} h_norm={h_norm:.2f} alpha={alpha:.4f}')
    inj = [f'{e}是一种{e2g[e]}。' for e in es]
    base_final = forward_states(model, inj)
    cos_base = np.array([cos(base_final[i], op_final[e])
                         for i, e in enumerate(es)])
    vecs = [op_final[e] for e in es]
    S = forward_states(model, inj, inject_l=29, add_vecs=vecs, dose=alpha)
    dc = np.array([cos(S[i], op_final[e]) - cos_base[i]
                   for i, e in enumerate(es)])
    med = float(np.median(dc))
    r34 = json.loads((ROOT / 'tests/glm5/result/p4034_xsteer/'
                      'report_main_gemma.json').read_text(
        encoding='utf-8'))
    ref = float(np.median(np.asarray(
        r34['sweep_delta_cos']['1.0']['same'], dtype=float)))
    ratio = med / ref
    out = RES / 'report_g4.json'
    out.write_text(json.dumps(
        {'alpha': alpha, 'op_med': op_med, 'h_norm': h_norm,
         'same_med': med, 'ref_4034': ref, 'ratio': ratio,
         'per_e': dc.tolist(),
         'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                  'duration_s': round(time.time() - t0, 1)}},
        ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'g4 same_med={med:+.4f} ref4034={ref:.4f} ratio={ratio:.3f} '
        f'-> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main', 'g4'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'g4':
        run_g4()
    else:
        main(smoke=(a.stage == 'smoke'))
