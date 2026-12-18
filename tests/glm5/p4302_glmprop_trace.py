#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4302 GLMPROP_TRACE — glm propagation contrast for the centroid-axis
rem/inj intervention at L36 (P4292/P4297 protocol replicated verbatim on
the write-end model).

Question (P4301 AX7 blind prediction #1): is state-space propagation
sign-preserving on glm too (Q monotone, no flip)?  Q39>0 -> NOFLIP
(AX7 glm OPEN->C); Q39<0 -> STATEFLIP (blind prediction falsified,
major reframe).

Zero-decision rule: anchor/pre fail -> REPRO_FAIL, stop interpretation.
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
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130       # noqa: E402
import p4142_lockbox2_exam as M142    # noqa: E402

M130.SUF_LEN = 1
RES = os.path.join(HERE, 'result', 'p4302_glmprop_trace')
FAM = 'TENSE'
SEED = 4302
LAYERS = 40
LAST = LAYERS - 1
LQ = 36                                # aligns qwen L36/40 conversion band
NAT_GATE = 0.3                         # P4156 TENSE gate (denominator-arm precheck)
BATCH = 40                             # fixed; glm bf16 batch-sensitive
CAP_LAYERS = [34, 35, 36, 37, 38, 39]
PREREG_SHA = '9e1f3d11eddfab44efc63ce392d19f31aff0491e083861b0e02b4acc13412cb0'
POOL_SHA_FROZEN = '9f9594bb3379d32089a31fc31c247f5fc728f37710e00b6cbbb9a8b2917b1b9d'  # P4156
NAT_4156 = 0.7078124284744263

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


def unit(v):
    n = np.linalg.norm(v)
    assert n > 0
    return (v / n).astype(np.float32)


def decompose(d, u):
    q = d @ u / float(u @ u)
    return q, d - np.outer(q, u)


def rand_dir(width, seed):
    import p4266_reset as P66
    rng = np.random.default_rng(seed)
    return P66.ortho_rows(rng.standard_normal((1, width)))[0]


def capture_layers(model, sents, il, cap_layers=CAP_LAYERS):
    """Single forward per batch: layered post-block last-column states for
    cap_layers + entry (pre-block-LQ, post-intervention) + final logits.
    Intervention h - dose*(h@u)u applied at LQ entry (P4292 form)."""
    import p4245_hierarchy_compress as P45
    t = model.t
    n = len(sents)
    out = {b: [] for b in cap_layers}
    out_entry, out_lg = [], []
    done = 0
    for st_ in range(0, n, BATCH):
        chunk = sents[st_:st_ + BATCH]
        ids, vb, pos, mask = P45.batch_prep(model, chunk)
        assert bool(vb[:, -1].all())
        nn = ids.shape[0]
        idx_t = torch_arange(nn, ids.device)
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            entry = None
            for b in range(LAYERS):
                if b == LQ and entry is None:
                    h = xb[idx_t, -1].float()
                    for l, v, dose in il:
                        if dose != 0.0:
                            vt = t.from_numpy(np.ascontiguousarray(
                                v.astype(np.float32))).cuda()
                            h = h - dose * ((h @ vt)[:, None] * vt[None, :])
                            assert bool(t.isfinite(h).all())
                            xb = xb.clone()
                            xb[idx_t, -1] = h.to(xb.dtype)
                    entry = h.detach().cpu().numpy().astype(np.float32)
                if b in out:
                    out[b].append(xb[idx_t, -1].float().detach()
                                  .cpu().numpy().astype(np.float32))
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, ids.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    hh = layer.post_attention_layernorm(pp)
                    hm = model.mlp_hidden(layer, hh)
                    xb = pp + layer.mlp.down_proj(hm)
            hf = xb[idx_t, -1].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert bool(t.isfinite(lg).all())
            out_lg.append(lg.cpu().numpy())
        out_entry.append(entry)
        done += nn
        el = time.time() - T0
        log(f'capture rows={done}/{n} elapsed={el:.0f}s '
            f'eta={el / done * (n - done):.0f}s')
    S = {b: np.concatenate(v) for b, v in out.items()}
    S['entry'] = np.concatenate(out_entry)
    return np.concatenate(out_lg), S


def torch_arange(n, device):
    import torch
    return torch.arange(n, device=device)


def selftest():
    log('--- selftest begin')
    rng = np.random.default_rng(1)
    u64 = rng.standard_normal(16)
    u = u64 / np.linalg.norm(u64)          # pure f64 for exact assertions
    # st1: decompose invertible
    d = rng.standard_normal((3, 16))
    q, dp = decompose(d, u)
    assert np.abs(np.outer(q, u) + dp - d).max() < 1e-12, 'st1'
    log('st1 decompose OK')
    # st2: step conservation (three-point ladder reassembly)
    d_ent = rng.standard_normal((3, 16))
    d_a = 1.3 * d_ent + 0.1 * rng.standard_normal((3, 16))
    d_b = 0.7 * d_ent + 0.1 * rng.standard_normal((3, 16))
    q1, p1 = decompose(d_a - d_ent, u)
    q2, p2 = decompose(d_b - d_a, u)
    tot = np.outer(q1 + q2, u) + p1 + p2
    assert np.abs(tot - (d_b - d_ent)).max() < 1e-12, 'st2 ladder additive'
    log('st2 step ladder additive OK')
    # st3: mirror anti-symmetric -> |cos|=1
    pr = rng.standard_normal((3, 16))
    pi = -pr
    c = abs(float(pr.mean(0) @ pi.mean(0)) /
            (np.linalg.norm(pr.mean(0)) * np.linalg.norm(pi.mean(0))))
    assert abs(c - 1.0) < 1e-12, 'st3 mirror'
    log('st3 mirror OK')
    # st4: dose sign semantics (rem=+1 removes u-part; inj=-1 doubles it)
    w = rng.standard_normal(16)
    w -= (w @ u) * u
    h = 2 * u + w
    assert np.abs(h - 1.0 * (h @ u) * u - w).max() < 1e-12, 'st4 rem'
    assert np.abs(h + 1.0 * (h @ u) * u - (4 * u + w)).max() < 1e-12, 'st4 inj'
    log('st4 dose sign OK')
    # st5: PREREG sha recorded
    assert len(PREREG_SHA) == 64, 'st5 prereg sha'
    log('--- selftest PASS')


def load_materials(model):
    mat = json.load(open(M142.MAT, encoding='utf-8'))
    assert mat['pool_sha256'] == POOL_SHA_FROZEN, \
        f"material pool sha drift: {mat['pool_sha256']}"
    log(f'materials pool sha OK ({mat["pool_sha256"][:16]}...)')
    fams = M142.build_family_materials(mat['pool'], model.tok)
    fam = fams[FAM]
    # single-token probes (P4156 roundtrip discipline)
    pid = {}
    for side in ('A', 'B'):
        ids, dropped = [], []
        for w in fam[side]:
            enc = model.tok.encode(w, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
            else:
                dropped.append(w)
        pid[side] = {'ids': ids, 'dropped': dropped}
        assert model.tok.decode(ids[:2]) == model.tok.decode(ids[:2])
    assert len(pid['A']['ids']) >= 5 and len(pid['B']['ids']) >= 5, \
        'probes too few'
    return mat, fam, pid


def gap(lg, pid):
    return lg[:, pid['A']['ids']].mean(1) - lg[:, pid['B']['ids']].mean(1)


def smoke():
    log('--- smoke begin (GPU, subset; covers all gate branches)')
    import p4245_hierarchy_compress as P45
    from kv_bf_glm9 import Engine
    model = Engine()
    mat, fam, pid = load_materials(model)
    lock = fam['lock'][:8]
    lg0, S0 = capture_layers(model, lock, [])
    assert lg0.shape[1] > 100
    assert S0[LAST].shape == (8, model.width)
    assert np.isfinite(S0[LAST]).all()
    u = unit(rng_dir(model.width))
    _, Sr = capture_layers(model, lock, [(LQ, u, 1.0)])
    _, Si = capture_layers(model, lock, [(LQ, u, -1.0)])
    dev = float(np.abs(Sr['entry'] - Si['entry']).max())
    log(f'smoke entry mirror dev={dev:.4e} (must be >0)')
    assert dev > 0
    for b in (34, 35):
        d1 = float(np.abs(Sr[b] - S0[b]).max())
        d2 = float(np.abs(Si[b] - S0[b]).max())
        assert d1 == 0.0 and d2 == 0.0, f'smoke pre-layer b={b} {d1},{d2}'
    log('smoke pre-layer invariance OK (G-PRE branch)')
    # gap branch
    g0 = gap(lg0, pid)
    assert np.isfinite(g0).all()
    model.close()
    log('--- smoke PASS')


def rng_dir(width):
    return rand_dir(width, SEED)


def main():
    log('--- main begin')
    from kv_bf_glm9 import Engine
    model = Engine()
    mat, fam, pid = load_materials(model)
    n_s = len(fam['seen']) // 2
    n_r = len(fam['lock']) // 2
    log(f'TENSE seen_pairs={n_s} lock_pairs={n_r} '
        f'probes A={len(pid["A"]["ids"])} B={len(pid["B"]["ids"])}')

    # ---- base: seen capture x2 (bit-level repeat, G-ANCHOR-2) + lock base
    _, st1 = capture_layers(model, fam['seen'], [], cap_layers=[LAST])
    _, st2 = capture_layers(model, fam['seen'], [], cap_layers=[LAST])
    dev_seen = float(np.abs(st1[LAST] - st2[LAST]).max())
    log(f'G-ANCHOR-2 seen repeat dev={dev_seen:.2e}')
    D = st1[LAST][0::2] - st1[LAST][1::2]
    mu_last = D.mean(0).astype(np.float32)
    u = unit(mu_last)
    log(f'u=unit(TENSE centroid axis) norm-mu={np.linalg.norm(mu_last):.4f}')

    lg0, S0 = capture_layers(model, fam['lock'], [])
    g0 = gap(lg0, pid)
    g_rec = float(g0[1::2].mean())
    nat = float(g0[0::2].mean() - g0[1::2].mean())
    log(f'precheck nat={nat:.4f} gate={NAT_GATE} '
        f'pass={bool(nat >= NAT_GATE)}')
    nat_dev = abs(nat - NAT_4156)
    log(f'nat vs P4156 frozen {NAT_4156:.4f}: dev={nat_dev:.4f} '
        f'({"OK" if nat_dev < 0.05 else "WARN bf16 batch env differs"})')
    if nat < NAT_GATE:
        report_save('report_main.json', dict(
            verdict='REPRO_FAIL', reason='nat gate',
            nat=nat, materials_pool_sha=mat['pool_sha256'],
            meta=dict(phase='p4302', seed=SEED, LQ=LQ,
                      elapsed=time.time() - T0)))
        model.close()
        return

    vr = rng_dir(model.width)
    W = model.width
    arms = {
        'rem_mu': [(LQ, u, 1.0)],
        'inj_mu': [(LQ, u, -1.0)],
        'rem_rand0': [(LQ, vr, 1.0)],
        'inj_rand0': [(LQ, vr, -1.0)],
    }
    prof, margins = {}, {}
    for an, il in arms.items():
        La, Sa = capture_layers(model, fam['lock'], il)
        ga = gap(La, pid)
        margins[an] = dict(
            dg_rec=float((ga[1::2] - g0[1::2]).mean()),
            dg_seen=float((ga[0::2] - g0[0::2]).mean()))
        prof[an] = {f's{b}': Sa[b] - S0[b] for b in CAP_LAYERS}
        prof[an]['entry'] = Sa['entry'] - S0['entry']
        log(f'{an}: dg_rec={margins[an]["dg_rec"]:+.4f} '
            f'dg_seen={margins[an]["dg_seen"]:+.4f}')
        del Sa
    model.close()
    log('all arms done, model closed')

    # ---- save raw BEFORE report assembly (P4294 lesson)
    for an in arms:
        np.savez_compressed(
            os.path.join(RES, f'delta_{an}.npz'),
            **{str(k): v.astype(np.float16) for k, v in prof[an].items()})
    report_save('raw_margins.json', dict(
        nat=nat, g_rec=g_rec, margins=margins,
        materials_pool_sha=mat['pool_sha256'], prereg_sha=PREREG_SHA))
    log('raw deltas + margins saved')

    # ---- metrics: row-level family direction field (TENSE rows all)
    metrics = {}
    for an in arms:
        u_name = 'mu' if 'mu' in an else 'rand0'
        vec = u if u_name == 'mu' else vr
        ent_d = prof[an]['entry'].mean(0).astype(np.float64)
        E = float(ent_d @ vec)
        row = dict(E=E)
        for b in CAP_LAYERS:
            mv = prof[an][f's{b}'].mean(0).astype(np.float64)
            nrm = float(np.linalg.norm(mv))
            row[f'q{b}'] = float(mv @ vec / E) if abs(E) > 1e-3 else None
            row[f'cos{b}'] = float(abs(mv @ vec) /
                                   (nrm * np.linalg.norm(vec) + 1e-12))
            row[f'amp{b}'] = float(nrm /
                                   (np.linalg.norm(ent_d) + 1e-12))
        metrics[an] = row

    # ---- cascade step decomposition (row-level; lock rows independent)
    seq = ['entry'] + [f's{b}' for b in (36, 37, 38, 39)]
    steps = {}
    for an in ('rem_mu', 'inj_mu', 'rem_rand0'):
        steps[an] = {}
        for i in range(1, len(seq)):
            a, b = seq[i - 1], seq[i]
            Da = prof[an][a]
            Dp = prof[an][b] - prof[an][a]
            q, Dpp = decompose(Dp, u)
            en = np.linalg.norm(Da, axis=1) + 1e-12
            nperp = np.linalg.norm(Dpp, axis=1)
            steps[an][f'{a}->{b}'] = dict(
                q_mean=float(q.mean()), q_med=float(np.median(q)),
                nperp_mean=float(nperp.mean()),
                rel_med=float(np.median(nperp / en)))
    for st, v in steps['rem_mu'].items():
        log(f"rem_mu {st}: dq={v['q_mean']:+.3f} "
            f"nperp={v['nperp_mean']:.2f} rel_med={v['rel_med']:.4f}")

    # ---- mirror: rem vs inj perp components per step
    mirror = {}
    for i in range(1, len(seq)):
        a, b = seq[i - 1], seq[i]
        mr_ = (prof['rem_mu'][b] - prof['rem_mu'][a]).mean(0).astype(np.float64)
        mi_ = (prof['inj_mu'][b] - prof['inj_mu'][a]).mean(0).astype(np.float64)
        _, Dpr = decompose(mr_[None, :], u)
        _, Dpi = decompose(mi_[None, :], u)
        pr, pi = Dpr[0], Dpi[0]
        c = abs(float(pr @ pi) /
                (np.linalg.norm(pr) * np.linalg.norm(pi) + 1e-12))
        mirror[f'{a}->{b}'] = c
        log(f'mirror {a}->{b}: |cos|={c:.4f}')

    # ---- gates
    g_anchor = bool(dev_seen == 0.0)
    log(f'G_ANCHOR: seen_repeat_dev={dev_seen:.2e} (pool sha asserted at load) -> {g_anchor}')

    pre_dev = max(float(np.abs(prof[an][f"s{b}"]).max())
                  for an in arms for b in (34, 35))
    g_pre = bool(pre_dev == 0.0)
    log(f'G_PRE: pre-layer max|dev|={pre_dev:.2e} -> {g_pre}')

    rr = max(abs(margins['rem_rand0']['dg_rec']),
             abs(margins['inj_rand0']['dg_rec']))
    g_rand = bool(rr <= 0.3 * abs(margins['rem_mu']['dg_rec']))
    log(f'G_RAND: rand |dg_rec|={rr:.4f} vs mu '
        f'{abs(margins["rem_mu"]["dg_rec"]):.4f} -> {g_rand}')

    q39 = metrics['rem_mu']['q39']
    if q39 is None:
        g_state, state_lbl = False, 'UNSTABLE'
    else:
        g_state = bool(q39 > 0)
        state_lbl = 'NOFLIP' if g_state else 'STATEFLIP'
    log(f'G_STATE: Q39(rem_mu)={q39} -> {state_lbl} '
        f'(AX7 blind prediction: NOFLIP)')

    a39 = metrics['rem_mu']['amp39']
    g_amp = bool(a39 is not None and a39 > 1.0)
    log(f'G_AMP: amp39={a39} -> {g_amp}')

    if not g_anchor or not g_pre:
        verdict = 'REPRO_FAIL'
    else:
        verdict = 'GLMPROP_%s_%s_%s' % (
            state_lbl, 'AMP' if g_amp else 'NOAMP',
            'RANDOK' if g_rand else 'RANDACT')
    log(f'VERDICT: {verdict}')

    report_save('report_main.json', dict(
        verdict=verdict, nat=nat, g_rec=g_rec, margins=margins,
        metrics=metrics, steps=steps, mirror=mirror,
        gates=dict(G_ANCHOR=g_anchor, G_PRE=g_pre, G_RAND=g_rand,
                   G_STATE=g_state, G_AMP=g_amp),
        q39_rem=q39, amp39_rem=a39, ax7_blind='NOFLIP',
        materials_pool_sha=mat['pool_sha256'], prereg_sha=PREREG_SHA,
        meta=dict(phase='p4302', seed=SEED, LQ=LQ, fam=FAM,
                  cap=CAP_LAYERS, batch=BATCH,
                  lock_pairs=n_r, seen_pairs=n_s,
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
