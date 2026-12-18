#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4297 GPROP_TRACE — gemma propagation contrast for the L31 Vsh2
projection intervention (P4292/P4295 qwen protocol replicated verbatim
on the direct-pass model).

Question: is the "sign flip at readout only" structure (qwen NOFLIP in
state space) model-general, or does gemma (direct-pass model) diverge at
the propagation level?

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

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4297_gprop_trace')
FAMS = ['家电', '乐器', '服装']
SEED = 4297
A0_G = -1.8955500721931458          # P4272 frozen anchor
LQ = 31                              # 31/34 = 0.912 ~ qwen L36/40
N_LAYERS = 34
CAP_MIN = 28
BATCH = 72                           # P4272/P69 batch env (bf16-sensitive)
CAP_LAYERS = [28, 29, 30, 31, 32, 33]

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


def rand_dir(width):
    import p4266_reset as P66
    rng = np.random.default_rng(SEED)
    return P66.ortho_rows(rng.standard_normal((1, width)))[0]


def decompose(d, u):
    """Split vectors (n,k) into u-parallel coefficients and orthogonal
    residuals."""
    n = np.linalg.norm(u)
    q = d @ u / (n * n)
    return q, d - np.outer(q, u)


def capture_layers(model, prompts_meta, il):
    """Single forward: layered post-block readout-column states for
    CAP_LAYERS + entry (pre-block-LQ, post-intervention) + final logits.
    Intervention h - dose*(h@u)u applied at LQ entry (P4272/P4292 form)."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    import p4077_gemmascale as P77
    t = model.t
    n = len(prompts_meta)
    out = {b: [] for b in CAP_LAYERS}
    out_entry, out_lg = [], []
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
            xb, ang = P77.forward_to(model, ids, pos, mask, width, CAP_MIN)
            entry = None
            for b in range(CAP_MIN, N_LAYERS):
                if b == LQ and entry is None:
                    h = xb[idx_t, ro_t].float()
                    for l, v, dose in il:
                        if dose != 0.0:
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
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    hh = model.mlp_hidden(
                        layer, layer.pre_feedforward_layernorm(pp))
                    xb = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
            out_entry.append(entry)
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert bool(torch.isfinite(lg).all())
            out_lg.append(lg.cpu().numpy())
            log(f'packet rows={st_ + nn}/{n}')
    S = {b: np.concatenate(v) for b, v in out.items()}
    S['entry'] = np.concatenate(out_entry)
    return np.concatenate(out_lg), S


def selftest():
    log('--- selftest begin')
    rng = np.random.default_rng(1)
    u = rng.standard_normal(16)
    u /= np.linalg.norm(u)
    # st1: Q/cos/amp on known decomposition
    d_ent = np.array([2.0, -3.0, 1.0])[:, None] * u[None, :]
    d_b = 1.5 * d_ent + rng.standard_normal((3, 16)) * 0.1
    q, dp = decompose(d_b, u)
    assert q.shape == (3,)
    rec = np.outer(q, u) + dp
    assert np.abs(rec - d_b).max() < 1e-12, 'st1 decompose not invertible'
    log('st1 decompose OK')
    # st2: step conservation (entry->b difference decomposes additively)
    d_a = 0.5 * d_ent
    q1, p1 = decompose(d_a - d_ent, u)
    q2, p2 = decompose(d_b - d_a, u)
    tot = np.outer(q1 + q2, u) + p1 + p2
    assert np.abs(tot - (d_b - d_ent)).max() < 1e-12, 'st2 conservation'
    log('st2 step conservation OK')
    # st3: mirror — exact anti-symmetric perp pair -> |cos|=1
    pr = rng.standard_normal((3, 16))
    pi = -pr
    mr, mi = pr.mean(0), pi.mean(0)
    c = abs(float(mr @ mi) / (np.linalg.norm(mr) * np.linalg.norm(mi)))
    assert abs(c - 1.0) < 1e-12, 'st3 mirror'
    log('st3 mirror OK')
    # st4: dose sign semantics (rem=+1 removes, inj=-1 reverses)
    h = np.array([[2.0] + [0.0] * 15])  # h = 2u + w, w = 0 here
    w = rng.standard_normal(16)
    w -= (w @ u) * u               # orthogonal component
    h = 2 * u + w
    for dose, expect in ((1.0, w), (-1.0, 4 * u + w)):
        hh = h - dose * (h @ u) * u
        assert np.abs(hh - expect).max() < 1e-12, f'st4 dose={dose}'
    log('st4 dose sign OK')
    # st5: f16 npz round trip
    a = rng.standard_normal((5, 16)).astype(np.float16)
    r = a.astype(np.float64).astype(np.float16)
    assert np.array_equal(a, r), 'st5 f16 roundtrip'
    log('st5 f16 OK')
    log('--- selftest PASS')


def smoke():
    log('--- smoke begin (GPU, subset)')
    import p4266_reset as P66
    import p4269_gainscan as P69
    from kv_bf_gemma3 import Engine
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    sub = pm[:8]
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(LQ, keys_data)
    u = Vsh[2] / np.linalg.norm(Vsh[2])
    vr = rand_dir(model.width)
    lg0, S0 = capture_layers(model, sub, [])
    assert lg0.shape[1] == len(cids) or lg0.shape[1] > 100
    assert S0[33].shape == (8, model.width)
    assert np.isfinite(S0[33]).all()
    _, Sr = capture_layers(model, sub, [(LQ, u, 1.0)])
    _, Si = capture_layers(model, sub, [(LQ, u, -1.0)])
    dev = float(np.abs(Sr['entry'] - Si['entry']).max())
    log(f'smoke entry mirror dev={dev:.4e} (must be >0)')
    assert dev > 0
    # pre-layer invariance: arms identical to base before LQ
    for b in (28, 29, 30):
        d1 = float(np.abs(Sr[b] - S0[b]).max())
        d2 = float(np.abs(Si[b] - S0[b]).max())
        assert d1 == 0.0 and d2 == 0.0, f'smoke pre-layer dev b={b} {d1},{d2}'
    log('smoke pre-layer invariance OK')
    model.close()
    log('--- smoke PASS')


def main():
    log('--- main begin')
    import p4266_reset as P66
    import p4269_gainscan as P69
    from kv_bf_gemma3 import Engine
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    log(f'prompts={len(pm)}')
    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(LQ, keys_data)
    u = Vsh[2] / np.linalg.norm(Vsh[2])
    vr = rand_dir(model.width)
    arms = {
        'rem_Vsh2': [(LQ, u, 1.0)],
        'inj_Vsh2': [(LQ, u, -1.0)],
        'rem_rand0': [(LQ, vr, 1.0)],
        'inj_rand0': [(LQ, vr, -1.0)],
    }

    # base arm
    lg0, S0 = capture_layers(model, pm, [])
    m0, ents = P69.margins_of(lg0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev_a0 = abs(a0 - A0_G)
    log(f'anchor a0={a0:.10f} dev_vs_4272={dev_a0:.2e}')
    # margins are per-ENTITY (36); family mapping over ents
    fam_mask = {g: np.array([e2g[e] == g for e in ents]) for g in FAMS}
    row_fam = np.array([e2g[pmr['e']] for pmr in pm])

    margins = {}
    prof = {}
    for an, il in arms.items():
        La, Sa = capture_layers(model, pm, il)
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        dm = ma - m0
        margins[an] = {g: float(dm[fam_mask[g]].mean()) for g in FAMS}
        prof[an] = {f's{b}': Sa[b] - S0[b] for b in CAP_LAYERS}
        prof[an]['entry'] = Sa['entry'] - S0['entry']
        log(f'{an}: margins ' + ' '.join(
            f'{g}={margins[an][g]:+.4f}' for g in FAMS))
        del Sa
    model.close()
    log('all arms done, model closed')

    # ---- save raw deltas BEFORE report assembly (P4294 lesson)
    for an in arms:
        np.savez_compressed(
            os.path.join(RES, f'delta_{an}.npz'),
            **{str(k): v.astype(np.float16) for k, v in prof[an].items()})
    report_save('raw_margins.json', dict(
        a0=a0, dev_a0=dev_a0, margins=margins))
    log('raw deltas + margins saved')

    # ---- metrics per family (P4292 row-level family-mean protocol)
    metrics = {}
    for an in arms:
        u_name = 'Vsh2' if 'Vsh2' in an else 'rand0'
        vec = u if u_name == 'Vsh2' else vr
        metrics[an] = {}
        for g in FAMS:
            m = row_fam == g                # row-level mask (252)
            ent_d = prof[an]['entry'][m].mean(0).astype(np.float64)
            E = float(ent_d @ vec)
            row = dict(E=E)
            for b in CAP_LAYERS:
                mv = prof[an][f's{b}'][m].mean(0).astype(np.float64)
                nrm = float(np.linalg.norm(mv))
                row[f'q{b}'] = float(mv @ vec / E) if abs(E) > 1e-3 else None
                row[f'cos{b}'] = float(abs(mv @ vec) /
                                       (nrm * np.linalg.norm(vec) + 1e-12))
                row[f'amp{b}'] = float(nrm /
                                       (np.linalg.norm(ent_d) + 1e-12))
            metrics[an][g] = row

    # ---- cascade step decomposition (P4299 entity-unit protocol, 乐器)
    # P4295 pair-level protocol voided by P4299 (cross-entity pairs);
    # entity units = first row per entity, 乐器 12 units.
    seq = ['entry'] + [f's{b}' for b in (31, 32, 33)]
    row_fam_l = np.array([e2g[pmr['e']] for pmr in pm])
    ent_first = [i * 7 for i in range(36) if e2g[ents[i]] == '乐器']
    steps = {}
    for an in ('rem_Vsh2', 'inj_Vsh2', 'rem_rand0'):
        steps[an] = {}
        for i in range(1, len(seq)):
            a, b = seq[i - 1], seq[i]
            Da = prof[an][a][ent_first]
            Dp = prof[an][b][ent_first] - prof[an][a][ent_first]
            q, Dpp = decompose(Dp, u)
            en = np.linalg.norm(Da, axis=1) + 1e-12
            nperp = np.linalg.norm(Dpp, axis=1)
            steps[an][f'{a}->{b}'] = dict(
                q_mean=float(q.mean()),
                q_med=float(np.median(q)),
                nperp_mean=float(nperp.mean()),
                rel_med=float(np.median(nperp / en)))
    for st, v in steps['rem_Vsh2'].items():
        log(f"rem_Vsh2 {st}: dq={v['q_mean']:+.3f} "
            f"nperp={v['nperp_mean']:.2f} rel_med={v['rel_med']:.4f}")

    # ---- mirror: rem vs inj family-mean perp components (乐器 entity units)
    mirror = {}
    for i in range(1, len(seq)):
        a, b = seq[i - 1], seq[i]
        ma_ = prof['rem_Vsh2'][b][ent_first] - prof['rem_Vsh2'][a][ent_first]
        mi_ = prof['inj_Vsh2'][b][ent_first] - prof['inj_Vsh2'][a][ent_first]
        mr_ = ma_.mean(0).astype(np.float64)
        mi2 = mi_.mean(0).astype(np.float64)
        _, Dpr = decompose(mr_[None, :], u)
        _, Dpi = decompose(mi2[None, :], u)
        pr, pi = Dpr[0], Dpi[0]
        c = abs(float(pr @ pi) /
                (np.linalg.norm(pr) * np.linalg.norm(pi) + 1e-12))
        mirror[f'{a}->{b}'] = c
        log(f'mirror {a}->{b}: |cos|={c:.4f}')

    # ---- gates
    g_anchor = bool(dev_a0 < 1e-4)
    log(f'G_ANCHOR: dev={dev_a0:.2e} -> {g_anchor}')

    pre_dev = max(float(np.abs(prof[an][f's{b}']).max())
                  for an in arms for b in (28, 29, 30))
    g_pre = bool(pre_dev == 0.0)
    log(f'G_PRE: pre-layer max|dev|={pre_dev:.2e} -> {g_pre}')

    rr = max(abs(margins['rem_rand0']['乐器']),
             abs(margins['inj_rand0']['乐器']))
    g_rand = bool(rr <= 0.3 * abs(margins['rem_Vsh2']['乐器']))
    log(f'G_RAND: rand |乐器|={rr:.4f} vs Vsh2 '
        f'{abs(margins["rem_Vsh2"]["乐器"]):.4f} -> {g_rand}')

    q33 = metrics['rem_Vsh2']['乐器']['q33']
    if q33 is None:
        g_state, state_lbl = False, 'UNSTABLE'
    else:
        g_state = bool(q33 > 0)
        state_lbl = 'NOFLIP' if g_state else 'STATEFLIP'
    log(f'G_STATE: Q33(rem,乐器)={q33} -> {state_lbl}')

    a33 = metrics['rem_Vsh2']['乐器']['amp33']
    g_amp = bool(a33 is not None and a33 > 1.0)
    log(f'G_AMP: amp33={a33} -> {g_amp}')

    if not g_anchor or not g_pre:
        verdict = 'REPRO_FAIL'
    else:
        verdict = 'GPROP_%s_%s_%s' % (
            state_lbl, 'AMP' if g_amp else 'NOAMP',
            'RANDOK' if g_rand else 'RANDACT')
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict, a0=a0, dev_a0=dev_a0, margins=margins,
        metrics=metrics, steps=steps, mirror=mirror,
        gates=dict(G_ANCHOR=g_anchor, G_PRE=g_pre, G_RAND=g_rand,
                   G_STATE=g_state, G_AMP=g_amp),
        q33_rem=q33, amp33_rem=a33, meta=dict(
            phase='p4297', seed=SEED, LQ=LQ, cap=CAP_LAYERS,
            elapsed=time.time() - T0)))
    log('report written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    elif args.stage == 'smoke':
        smoke()
    else:
        main()
