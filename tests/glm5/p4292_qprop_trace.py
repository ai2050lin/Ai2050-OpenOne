#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4292 QPROP_TRACE — per-layer propagation of L36 Vsh2 intervention to
final state on qwen (P4283 next-1: locate the sign-flip layer).

Zero-decision rule: anchor fail -> REPRO_FAIL, stop interpretation.
"""
import os
import sys
import json
import time
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4292_qprop_trace')
P4282D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4282_qport')
P4283D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4283_qportb')
FAMS = ['家电', '乐器', '服装']
SEED = 4292
A0_4282 = 4.9000184535980225
LQ = 36
N_LAYERS = 40
BATCH = 48
CAP_LAYERS = [34, 35, 36, 37, 38, 39]   # post-block states

os.makedirs(RES, exist_ok=True)
T0 = time.time()
LOGF = os.path.join(RES, 'run_log.txt')


def log(msg):
    line = '[%s][%7.1fs] %s' % (time.strftime('%H:%M:%S'),
                                time.time() - T0, msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def report_save(name, rep):
    with open(os.path.join(RES, name), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    log(f'saved {name}')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rand_dirs():
    """P4282-seed deterministic rand directions (P4283 verbatim)."""
    rng = np.random.default_rng(4282)
    rands = []
    for i in range(6):
        v = rng.standard_normal(5120)
        rands.append(v / np.linalg.norm(v))
    return rands


# ------------------------------------------------------------------ bits
def flip_layer(qprof):
    """Earliest b in 37..39 with sign change vs Q36(=+1); None if none."""
    for b in (37, 38, 39):
        if qprof[b] < 0:
            return b
    return None


# ------------------------------------------------------------------ stages
def selftest():
    log('--- selftest begin')
    rng = np.random.default_rng(1)
    # st1: projection operator algebra (rem/inj mirror, dose=0 identity)
    v = rng.standard_normal(64)
    v /= np.linalg.norm(v)
    h = rng.standard_normal(64)
    h_rem = h - (h @ v) * v
    h_inj = h - (-1.0) * (h @ v) * v
    assert abs(h_rem @ v) < 1e-12
    assert np.allclose(h_inj, h + (h @ v) * v)
    assert np.allclose(h_inj - h, -(h_rem - h))   # entry deltas mirror
    log('st1 projection algebra OK')

    # st2: Q normalization; Q_entry=+1 by construction; mirror check
    d_ent = np.array([2.0, -1.0, 2.0])            # per-sample entry coef
    E = d_ent.mean()
    d_b = np.array([1.0, -0.5, 1.0])
    Q = d_b.mean() / E
    assert abs(Q - 0.5) < 1e-12
    d_inj = -d_ent
    assert abs(((-d_b).mean()) / d_inj.mean() - 0.5) < 1e-12
    log('st2 Q normalization OK')

    # st3: flip layer cell (synthetic profiles)
    assert flip_layer({37: 0.5, 38: -0.2, 39: -0.6}) == 38
    assert flip_layer({37: 0.5, 38: 0.4, 39: -0.1}) == 39
    assert flip_layer({37: 0.5, 38: 0.4, 39: 0.3}) is None
    assert flip_layer({37: -0.1, 38: -0.2, 39: -0.3}) == 37
    log('st3 flip layer OK')

    # st4: material assertions
    Vsh = np.load(os.path.join(P4282D, 'bank_Vsh.npy'))
    assert Vsh.shape == (12, 5120), Vsh.shape
    r0 = rand_dirs()[0]
    bl = json.load(open(os.path.join(P4282D, 'blind_predictions.json'),
                        encoding='utf-8'))
    assert bl['u_star'] == 'Vsh2'
    rep83 = json.load(open(os.path.join(P4283D, 'report_main.json'),
                           encoding='utf-8'))
    assert abs(rep83['results']['arms']['rem_Vsh2']['乐器'] - (-1.880)) < 5e-3
    assert abs(rep83['results']['arms']['inj_Vsh2']['乐器'] - 1.539) < 5e-3
    log('st4 material OK')

    # st5: capture layer index arithmetic
    assert LQ in CAP_LAYERS and max(CAP_LAYERS) == N_LAYERS - 1
    assert len(CAP_LAYERS) == 6
    log('st5 capture layers OK')

    report_save('selftest.json', dict(status='PASS', n_tests=5,
                                      elapsed=time.time() - T0))
    log('--- selftest PASS (5 tests)')


def smoke():
    log('--- smoke begin (GPU, subset)')
    from kv_bf_qwen14 import Engine
    import p4266_reset as P66
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    sub = pm[:8]
    u = np.load(os.path.join(P4282D, 'bank_Vsh.npy'))[2]
    lg, S = capture_layers(model, sub, [])
    assert np.isfinite(lg).all()
    assert S[36].shape == (8, 5120)
    assert np.isfinite(S[36]).all()
    _, Sr = capture_layers(model, sub, [(LQ, u, 1.0)])
    _, Si = capture_layers(model, sub, [(LQ, u, -1.0)])
    dev = float(np.abs(Sr['entry'] - Si['entry']).max())
    log(f'smoke entry mirror dev={dev:.4e}')
    assert dev > 0  # interventions active
    model.close()
    log('--- smoke PASS')


def capture_layers(model, prompts_meta, inter_list):
    """Local variant of P82.forward_qwen_capture: capture readout-column
    state post-block for CAP_LAYERS plus entry state after intervention;
    also returns final logits (bit-identical path to P82)."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = model.t
    n = len(prompts_meta)
    il = inter_list or []
    first_l = min((l for l, _, _ in il), default=N_LAYERS)
    entry_b = first_l if il else LQ          # base captures raw pre-block-LQ
    out = {b: [] for b in CAP_LAYERS}
    out_entry = []
    out_lg = []
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = prompts_meta[st_:st_ + BATCH]
            ids, vb, pos, mask, width = build_batch(
                [pm['ids'] for pm in chunk], model.tok.pad_token_id,
                'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            idx_t = torch.arange(nn, device=ids.device)
            ro_t = torch.from_numpy(cols).to(ids.device)
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            entry = None
            for b in range(N_LAYERS):
                if b == entry_b and entry is None:
                    h = xb[idx_t, ro_t].float()
                    for l, v, dose in il:
                        if l == first_l and dose != 0.0:
                            vt = t.from_numpy(np.ascontiguousarray(
                                v.astype(np.float32))).cuda()
                            h = h - dose * ((h @ vt)[:, None] *
                                            vt[None, :])
                            assert bool(t.isfinite(h).all())
                            xb = xb.clone()
                            xb[idx_t, ro_t] = h.to(xb.dtype)
                    entry = h.detach().cpu().numpy().astype(np.float32)
                if b in out:
                    hb = xb[idx_t, ro_t].float()
                    out[b].append(hb.detach().cpu().numpy()
                                  .astype(np.float32))
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    hh = model.mlp_hidden(
                        layer, layer.post_attention_layernorm(pp))
                    xb = pp + layer.mlp.down_proj(hh)
            if entry is None:
                entry = np.zeros((nn, xb.shape[2]), np.float32)
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            out_entry.append(entry)
            log(f'packet rows={st_ + nn}/{n}')
    S = {b: np.concatenate(v) for b, v in out.items()}
    S['entry'] = np.concatenate(out_entry)
    return np.concatenate(out_lg), S


def main():
    t0 = time.time()
    log('--- main begin')
    from kv_bf_qwen14 import Engine
    import p4266_reset as P66
    import p4269_gainscan as P69
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    log(f'prompts={len(pm)}')
    Vsh = np.load(os.path.join(P4282D, 'bank_Vsh.npy'))
    u = Vsh[2]
    vr = rand_dirs()[0]
    arms = {
        'rem_Vsh2': [(LQ, u, 1.0)],
        'inj_Vsh2': [(LQ, u, -1.0)],
        'rem_rand0': [(LQ, vr, 1.0)],
        'inj_rand0': [(LQ, vr, -1.0)],
    }

    # ---- base arm: layered capture + logits (bit-identical path to P82)
    lg0, S0 = capture_layers(model, pm, [])
    m0, ents = P69.margins_of(lg0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev_a0 = abs(a0 - A0_4282)
    log(f'anchor a0={a0:.10f} dev={dev_a0:.2e}')
    fam_mask = {g: np.array([e2g[e] == g for e in ents]) for g in FAMS}
    row_fam = np.array([e2g[pmr['e']] for pmr in pm])

    results = {'arms': {}}
    prof = {}
    margins = {}
    for an, il in arms.items():
        La, Sa = capture_layers(model, pm, il)
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        dm = ma - m0
        margins[an] = {g: float(dm[fam_mask[g]].mean()) for g in FAMS}
        log(f'{an}: margins ' + ' '.join(
            f'{g}={margins[an][g]:+.4f}' for g in FAMS))
        coefs = {}
        ent_d = Sa['entry'] - S0['entry']
        coefs['entry'] = ent_d @ u
        for b in CAP_LAYERS:
            coefs[b] = (Sa[b] - S0[b]) @ u
        prof[an] = coefs
        np.savez_compressed(
            os.path.join(RES, f'delta_{an}.npz'),
            entry=ent_d.astype(np.float32),
            **{f's{b}': (Sa[b] - S0[b]).astype(np.float32)
               for b in CAP_LAYERS})
        del Sa
        log(f'{an} layered capture + npz done')

    model.close()
    log('all arms done, model closed')

    # ---- metrics per family
    metrics = {}
    for an in arms:
        metrics[an] = {}
        for g in FAMS:
            m = row_fam == g
            E = float(prof[an]['entry'][m].mean())
            row = dict(E=E)
            for b in CAP_LAYERS:
                row[f'q{b}'] = float(prof[an][b][m].mean())
            row['E_stable'] = bool(abs(E) > 1e-3)
            if row['E_stable']:
                for b in CAP_LAYERS:
                    row[f'Q{b}'] = row[f'q{b}'] / E
            metrics[an][g] = row
    # alignment & amplification from saved deltas
    for an in arms:
        d = np.load(os.path.join(RES, f'delta_{an}.npz'))
        u_name = 'Vsh2' if 'Vsh2' in an else 'rand0'
        vec = (u if u_name == 'Vsh2' else vr).astype(np.float32)
        for g in FAMS:
            m = row_fam == g
            row = metrics[an][g]
            ent_norm = float(np.linalg.norm(d['entry'][m].mean(0)))
            for b in CAP_LAYERS:
                mv = d[f's{b}'][m].mean(0).astype(np.float64)
                nrm = float(np.linalg.norm(mv))
                row[f'cos{b}'] = float(abs(mv @ vec) /
                                       (nrm * np.linalg.norm(vec) + 1e-12))
                row[f'amp{b}'] = nrm / (ent_norm + 1e-12)
            row['ent_norm'] = ent_norm

    # ---- gates
    g_anchor = bool(dev_a0 < 1e-6)
    rep83 = json.load(open(os.path.join(P4283D, 'report_main.json'),
                           encoding='utf-8'))
    dev_marg = max(
        abs(margins['rem_Vsh2'][g] -
            rep83['results']['arms']['rem_Vsh2'][g]) for g in FAMS)
    dev_marg = max(dev_marg, max(
        abs(margins['inj_Vsh2'][g] -
            rep83['results']['arms']['inj_Vsh2'][g]) for g in FAMS))
    g_anchor = g_anchor and dev_marg < 1e-3
    log(f'G_ANCHOR: dev_a0={dev_a0:.2e} dev_margins={dev_marg:.2e} '
        f'-> {g_anchor}')

    row_rem = metrics['rem_Vsh2']['乐器']
    if row_rem['E_stable']:
        Qv = {b: row_rem[f'Q{b}'] for b in CAP_LAYERS}
        bstar = flip_layer(Qv)
        q39 = Qv[39]
        g_flip = bool(q39 < 0)
    else:
        bstar, q39, g_flip = None, None, False
    log(f'G_FLIP: Q39(rem,乐器)={q39} b*={bstar} -> {g_flip}')

    a39r = metrics['rem_Vsh2']['乐器']['amp39']
    a39i = metrics['inj_Vsh2']['乐器']['amp39']
    g_amp = bool(a39r > 1.0 and a39i > 1.0)
    log(f'G_AMP: A39 rem={a39r:.3f} inj={a39i:.3f} -> {g_amp}')

    rr = max(abs(margins['rem_rand0']['乐器']),
             abs(margins['inj_rand0']['乐器']))
    g_rand_m = bool(rr <= 0.3 * abs(margins['rem_Vsh2']['乐器']))
    d_r = np.load(os.path.join(RES, 'delta_rem_rand0.npz'))
    d_v = np.load(os.path.join(RES, 'delta_rem_Vsh2.npz'))
    norm_ok = True
    for b in (37, 38, 39):
        nr = float(np.linalg.norm(d_r[f's{b}'], axis=1).mean())
        nv = float(np.linalg.norm(d_v[f's{b}'], axis=1).mean())
        if nr > 0.3 * nv:
            norm_ok = False
    g_rand = bool(g_rand_m and norm_ok)
    log(f'G_RAND: margin gate={g_rand_m} norm gate={norm_ok} -> {g_rand}')

    if not g_anchor:
        verdict = 'REPRO_FAIL'
    else:
        verdict = 'QPROP_%s_%s_%s' % (
            f'FLIP@L{bstar}' if g_flip else 'NOFLIP',
            'AMP' if g_amp else 'NOAMP',
            'RANDOK' if g_rand else 'RANDACT')
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict, a0=a0, dev_a0=dev_a0, dev_margins=dev_marg,
        margins=margins, metrics=metrics, gates=dict(
            G_ANCHOR=g_anchor, G_FLIP=g_flip, G_AMP=g_amp, G_RAND=g_rand),
        flip_layer=bstar, q39_rem=q39, meta=dict(
            phase='p4292', seed=SEED, elapsed=time.time() - t0)))
    log('report written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    a = ap.parse_args()
    dict(selftest=selftest, smoke=smoke, main=main)[a.stage]()
