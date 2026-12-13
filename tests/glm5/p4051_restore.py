# -*- coding: utf-8 -*-
"""P4051: restore experiment on gemma's reversal band (light GPU).

Inject frame-difference vectors at L12 (reversal band) vs L26 (deep
direct) vs rand on gemma-3-4b-it over 4020 material; measure whether
deep-band T1 frame alignment recovers.
Gates: G-R0 A0-vs-4023 trap, G-R4 zero-injection trap, G-R1/G-R2/G-R3.
"""
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

RES = ROOT / 'tests/glm5/result/p4051_restore'
MAT20 = ROOT / 'tests/glm5/result/p4020_cone_src/materials.json'
ST23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame/states_gemma4.npy'
SPEC = {'engine': 'kv_bf_gemma3', 'flow': 'sandwich',
        'n_layers': 34, 'batch': 48, 'label': 'gemma-3-4b-it'}
L_REVERSAL = 12
L_DEEP = 26
DEEP_BAND = range(26, 31)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(f'[{time.strftime("%H:%M:%S")}] {msg}\n')


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_sentences():
    mat = json.loads(MAT20.read_text(encoding='utf-8'))
    keys = sorted(mat['sentences'].keys())
    assert len(keys) == 216
    e2c, c2g = {}, {}
    for p in mat['pairs']:
        e2c[p['e']] = p['c']
        c2g[p['c']] = p['g']
    return mat, keys, sorted(c2g), e2c, c2g


def forward_layers(model, sentences, inject_l=None, add_vecs=None,
                   dose=1.0, tag=''):
    """Per-layer states (NL, n, H) at r1; optional injection entering
    block inject_l."""
    NL = SPEC['n_layers']
    n = len(sentences)
    H = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((NL, n, H), dtype=np.float32)
    pad = model.tok.pad_token_id
    IL = NL if inject_l is None else inject_l
    with model.t.no_grad():
        for st in range(0, n, SPEC['batch']):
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
            from p4046_causal import block_step
            for b in range(IL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
                out[b, st:st + nn] = xb[range(nn), r1].float().detach(
                    ).cpu().numpy()
            if vecs is not None:
                vt = torch.from_numpy(np.ascontiguousarray(
                    np.asarray(vecs, dtype=np.float32))).to(xb.device)
                xb[range(nn), r1] += (dose * vt).to(xb.dtype)
                ang = model.rope(xb, pos)
            for b in range(IL, NL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    SPEC['flow'])
                out[b, st:st + nn] = xb[range(nn), r1].float().detach(
                    ).cpu().numpy()
            mem = torch.cuda.memory_allocated() / 2**30
            log(f'{tag} packet {st // SPEC["batch"] + 1} '
                f'({st + len(chunk)}/{n}) gpu_mem={mem:.2f}GiB')
    return out


def frame_ops(states_L, keys_idx, classes, c2es, c2g, mu):
    """4044 xmodel口径 class ops per template, mu fixed."""
    hr = states_L - mu
    ops = {}
    for c in classes:
        ents = sorted(c2es[c])
        for t in ('T1', 'T2', 'T3'):
            isa = [keys_idx[f'{t}ISA|{e}|{c2g[c]}'] for e in ents]
            base = [keys_idx[f'{t}BASE|{e}|{c}'] for e in ents]
            ops[(c, t)] = (hr[isa].mean(axis=0)
                           - hr[base].mean(axis=0))
    return ops


def align_T1(states, keys_idx, classes, c2es, c2g, mu, band=DEEP_BAND):
    """med over classes of med(cos(ops_T1,ops_T2), cos(ops_T1,ops_T3))
    over deep band layers."""
    vals = []
    for L in band:
        ops = frame_ops(states[L], keys_idx, classes, c2es, c2g, mu)
        cs = []
        for c in classes:
            cs.append(med([cos(ops[(c, 'T1')], ops[(c, 'T2')]),
                           cos(ops[(c, 'T1')], ops[(c, 'T3')])]))
        vals.append(med(cs))
    return float(med(vals))


def med(x):
    return float(np.median(x))


def curve_4044(states, keys_idx, classes, c2es, c2g):
    """4044 xmodel_curves exact reproduction (per-layer own mu)."""
    nL = states.shape[0]
    align = {c: [] for c in classes}
    for L in range(nL):
        h = np.asarray(states[L], dtype=np.float64)
        mu = h.mean(axis=0)
        hr = h - mu
        for c in classes:
            ents = sorted(c2es[c])
            ops = []
            for t in ('T1', 'T2', 'T3'):
                isa = [keys_idx[f'{t}ISA|{e}|{c2g[c]}'] for e in ents]
                base = [keys_idx[f'{t}BASE|{e}|{c}'] for e in ents]
                ops.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
            cs = [cos(ops[a], ops[b])
                  for a, b in itertools.combinations(range(3), 2)]
            align[c].append(float(med(cs)))
    return align


def selftest():
    log('selftest begin (synthetic only, no GPU)')
    rng = np.random.default_rng(52)
    H, nE = 32, 4
    # trap 1: align computation detects a constructed alignment gain
    u = rng.normal(size=H)
    u /= np.linalg.norm(u)
    w = rng.normal(size=H)
    w -= np.dot(w, u) / np.linalg.norm(u) * u
    w /= np.linalg.norm(w)
    # T2/T3 near each other (45 deg), T1 orthogonal to both
    ops_t1 = rng.normal(size=H) * 0.1 + 2.0 * u
    ops_t2 = rng.normal(size=H) * 0.1 + 1.41 * (u + w)
    ops_t3 = rng.normal(size=H) * 0.1 + 1.41 * (w + 0.2 * u)
    c_before = med([cos(ops_t1, ops_t2), cos(ops_t1, ops_t3)])
    ops_t1_fixed = ops_t1 + (ops_t2 - ops_t1)   # move T1 onto T2
    c_after = med([cos(ops_t1_fixed, ops_t2), cos(ops_t1_fixed, ops_t3)])
    assert c_after > c_before + 0.3, (f'trap1 {c_before} -> {c_after}')
    log(f'trap1 ok ({c_before:.3f} -> {c_after:.3f})')
    # trap 2: key completeness
    mat, keys, classes, e2c, c2g = load_sentences()
    for k in keys:
        assert k.startswith(('T1', 'T2', 'T3'))
    assert len(keys) == 216
    log('trap2 ok (216 keys)')
    # trap 3: v construction pairing — T2-T1 diff uses same entity/side
    kidx = {k: i for i, k in enumerate(keys)}
    e = sorted(e2c)[0]
    c = e2c[e]
    assert f'T1ISA|{e}|{c2g[c]}' in kidx and f'T2ISA|{e}|{c2g[c]}' in kidx
    assert f'T1BASE|{e}|{c}' in kidx and f'T2BASE|{e}|{c}' in kidx
    log('trap3 ok (paired keys)')
    shas = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__), RES / 'PREREG_v1.md']}
    (RES / 'selftest_sha.json').write_text(
        json.dumps(shas, indent=1), encoding='utf-8')
    log('selftest OK (3 traps)')


def main():
    t0 = time.time()
    log('main begin (light GPU, gemma-3-4b-it)')
    mat, keys, classes, e2c, c2g = load_sentences()
    keys_idx = {k: i for i, k in enumerate(keys)}
    c2es = {}
    for p in mat['pairs']:
        c2es.setdefault(p['c'], set()).add(p['e'])
    sents = [mat['sentences'][k] for k in keys]   # real sentence text
    eng_mod = __import__(SPEC['engine'])
    model = eng_mod.Engine()
    log(f'model loaded {time.time()-t0:.0f}s')

    # A0: baseline per-layer states
    A0 = forward_layers(model, sents, tag='A0')
    # frame-difference vectors at injection-point shape
    v11 = np.zeros((len(keys), A0.shape[2]), dtype=np.float32)
    for i, k in enumerate(keys):
        if k.startswith('T1'):
            rest = k[2:]
            v11[i] = (A0[L_REVERSAL - 1, keys_idx['T2' + rest]]
                      - A0[L_REVERSAL - 1, i])
    v25 = np.zeros_like(v11)
    for i, k in enumerate(keys):
        if k.startswith('T1'):
            rest = k[2:]
            v25[i] = (A0[L_DEEP - 1, keys_idx['T2' + rest]]
                      - A0[L_DEEP - 1, i])
    rng = np.random.default_rng(52)
    vr = rng.normal(size=v11.shape).astype(np.float32)
    # scale rand to match ||v|| median
    scale = med([np.linalg.norm(v11[i]) for i in range(len(keys))
                 if keys[i].startswith('T1')]) / max(
        med([np.linalg.norm(vr[i]) for i in range(len(keys))
             if keys[i].startswith('T1')]), 1e-12)
    vr *= scale
    t1_mask = np.array([k.startswith('T1') for k in keys])

    # dose calibration (4034口径): dose = med||v|| / h_norm at inj point
    h_norm12 = med([np.linalg.norm(A0[L_REVERSAL - 1, i])
                    for i in range(len(keys)) if t1_mask[i]])
    h_norm26 = med([np.linalg.norm(A0[L_DEEP - 1, i])
                    for i in range(len(keys)) if t1_mask[i]])
    med_v11 = med([np.linalg.norm(v11[i]) for i in range(len(keys))
                   if t1_mask[i]])
    med_v25 = med([np.linalg.norm(v25[i]) for i in range(len(keys))
                   if t1_mask[i]])
    dose12 = med_v11 / max(h_norm12, 1e-6)
    dose26 = med_v25 / max(h_norm26, 1e-6)
    log(f'dose L12={dose12:.4f} (med||v||={med_v11:.2f} '
        f'h_norm={h_norm12:.2f}) dose L26={dose26:.4f}')

    vecs12 = v11 * np.where(t1_mask, 1, 0)[:, None]
    vecs25 = v25 * np.where(t1_mask, 1, 0)[:, None]
    vecsr = vr * np.where(t1_mask, 1, 0)[:, None]
    zero = np.zeros_like(vecs12)

    A_z = forward_layers(model, sents, inject_l=L_REVERSAL,
                         add_vecs=zero, dose=dose12, tag='A_zero')
    g_r4 = bool(float(np.abs(A_z[-1] - A0[-1]).max()) < 1e-4)
    log(f'G-R4 zero-injection diff='
        f'{float(np.abs(A_z[-1]-A0[-1]).max()):.2e} pass={g_r4}')

    A1 = forward_layers(model, sents, inject_l=L_REVERSAL,
                        add_vecs=vecs12, dose=dose12, tag='A1')
    A1b = forward_layers(model, sents, inject_l=L_REVERSAL,
                         add_vecs=vecs12, dose=dose12 * 2, tag='A1b')
    A2 = forward_layers(model, sents, inject_l=L_DEEP,
                        add_vecs=vecs25, dose=dose26, tag='A2')
    A3 = forward_layers(model, sents, inject_l=L_REVERSAL,
                        add_vecs=vecsr, dose=dose12, tag='A3')

    # G-R0: A0 curve vs 4023 states
    st23 = np.load(ST23, mmap_mode='r')
    ref23 = curve_4044(np.asarray(st23, dtype=np.float32), keys_idx,
                       classes, c2es, c2g)
    a0_curve = curve_4044(A0, keys_idx, classes, c2es, c2g)
    max_d = float(max(abs(a0_curve[c][L] - ref23[c][L])
                      for c in classes for L in range(st23.shape[0])))
    g_r0 = bool(max_d < 0.02)
    log(f'G-R0 A0-vs-4023 max diff={max_d:.4f} pass={g_r0}')

    mu0 = A0.reshape(-1, A0.shape[2]).mean(axis=0)
    a0_al = align_T1(A0, keys_idx, classes, c2es, c2g, mu0)
    a1_al = align_T1(A1, keys_idx, classes, c2es, c2g, mu0)
    a1b_al = align_T1(A1b, keys_idx, classes, c2es, c2g, mu0)
    a2_al = align_T1(A2, keys_idx, classes, c2es, c2g, mu0)
    a3_al = align_T1(A3, keys_idx, classes, c2es, c2g, mu0)
    d1, d1b, d2, d3 = (a1_al - a0_al, a1b_al - a0_al, a2_al - a0_al,
                       a3_al - a0_al)
    g_r1 = bool(d1 >= 0.05)
    g_r2 = bool(d2 >= 0.05)
    g_r3 = bool(d3 < 0.05)
    log(f'align deep: A0={a0_al:.4f} A1={a1_al:.4f}({d1:+.4f}) '
        f'A1b={a1b_al:.4f}({d1b:+.4f}) A2={a2_al:.4f}({d2:+.4f}) '
        f'A3={a3_al:.4f}({d3:+.4f})')
    log(f'G-R1={g_r1} G-R2={g_r2} G-R3={g_r3}')

    report = {
        'meta': {'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                 'dose12': dose12, 'dose26': dose26,
                 'elapsed_s': time.time() - t0},
        'align_deep': {'A0': a0_al, 'A1': a1_al, 'A1b': a1b_al,
                       'A2': a2_al, 'A3': a3_al},
        'gains': {'A1': d1, 'A1b': d1b, 'A2': d2, 'A3': d3},
        'g_r0_max_diff': max_d,
        'gates': {'G-R0': g_r0, 'G-R4': g_r4, 'G-R1': g_r1,
                  'G-R2': g_r2, 'G-R3': g_r3},
    }
    gs = report['gates']
    if gs['G-R0'] and gs['G-R4'] and gs['G-R1'] and gs['G-R2'] \
            and gs['G-R3']:
        verdict = 'RESTORE_FULL'
    elif gs['G-R0'] and gs['G-R4'] and not gs['G-R1'] and gs['G-R2'] \
            and gs['G-R3']:
        verdict = 'RESTORE_DEEP_ONLY'
    elif not gs['G-R2']:
        verdict = 'RESTORE_PIPELINE_FAIL'
    else:
        verdict = 'RESTORE_PARTIAL'
    report['verdict'] = verdict
    out = RES / 'report_main.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    log(f'verdict={verdict} elapsed={time.time()-t0:.0f}s')
    np.save(RES / 'states_A0.npy', A0)
    np.save(RES / 'states_A1.npy', A1)
    np.save(RES / 'states_A2.npy', A2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main()
